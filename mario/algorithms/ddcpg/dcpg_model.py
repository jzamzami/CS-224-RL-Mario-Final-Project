"""Networks for PPO / DCPG / DDCPG / DCPG+FI on the CS-224 Mario environment.

Observation: uint8 (4, 64, 84) frame stack, divided by 255 inside the model.
Like the course DDQN, the network also receives the previous action (one-hot),
because 4 frames do not show which buttons are held (holding A does not jump
again; it must be released and pressed again).

    obs ──► CNN encoder ──► z (256) ──┬─────────────────────────► dynamics discriminator(s) f(z, a, z')
                                      │
    prev action (one-hot) ────────────┴► fusion MLP ──► h (256) ──┬─► policy head π(a|s)
                                                                  └─► value head  V(s)

Everything above is ONE shared network θ (the "single unified architecture" of DCPG).
The discriminator works on the visual embedding z only, so it models the game's
dynamics, not the controller state.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

OBS_SHAPE = (4, 64, 84)


class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c0 = nn.Conv2d(c, c, 3, padding=1)
        self.c1 = nn.Conv2d(c, c, 3, padding=1)

    def forward(self, x):
        return x + self.c1(F.relu(self.c0(F.relu(x))))


class ImpalaEncoder(nn.Module):
    """IMPALA ResNet (channels 16-32-32), the encoder used by PPG/DCPG in the paper."""

    def __init__(self, in_ch=4, out_dim=256, channels=(16, 32, 32)):
        super().__init__()
        layers, c = [], in_ch
        for co in channels:
            layers += [nn.Conv2d(c, co, 3, padding=1), nn.MaxPool2d(3, 2, padding=1),
                       ResBlock(co), ResBlock(co)]
            c = co
        self.convs = nn.Sequential(*layers)
        with torch.no_grad():
            n = self.convs(torch.zeros(1, in_ch, *OBS_SHAPE[1:])).numel()
        self.fc = nn.Linear(n, out_dim)

    def forward(self, x):
        return F.relu(self.fc(F.relu(self.convs(x)).flatten(1)))


class NatureEncoder(nn.Module):
    """The course DDQN CNN (64 channels; 8x8/4, 4x4/2, 2x2/1) + FC. Cheaper than IMPALA."""

    def __init__(self, in_ch=4, out_dim=256):
        super().__init__()
        self.convs = nn.Sequential(
            nn.Conv2d(in_ch, 64, 8, 4), nn.ReLU(),
            nn.Conv2d(64, 64, 4, 2), nn.ReLU(),
            nn.Conv2d(64, 64, 2, 1), nn.ReLU(), nn.Flatten())
        with torch.no_grad():
            n = self.convs(torch.zeros(1, in_ch, *OBS_SHAPE[1:])).shape[1]
        self.fc = nn.Linear(n, out_dim)

    def forward(self, x):
        return F.relu(self.fc(self.convs(x)))


ENCODERS = {'impala': ImpalaEncoder, 'nature': NatureEncoder}


class Discriminator(nn.Module):
    """f(z_t, a_t, z_{t+1}) -> logit of "this transition is real". MLP [256, 256] + ReLU (paper App. D)."""

    def __init__(self, z_dim, n_actions, hidden=256):
        super().__init__()
        self.n_actions = n_actions
        self.net = nn.Sequential(nn.Linear(2 * z_dim + n_actions, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, 1))

    def forward(self, z, a, z_next):
        return self.net(torch.cat([z, F.one_hot(a.long(), self.n_actions).float(), z_next], -1)).squeeze(-1)


def _ortho(layer, gain):
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.zeros_(layer.bias)
    return layer


class ActorCritic(nn.Module):
    def __init__(self, n_actions, encoder='impala', n_disc=0, z_dim=256):
        super().__init__()
        self.n_actions, self.encoder_name = n_actions, encoder
        self.encoder = ENCODERS[encoder](OBS_SHAPE[0], z_dim)
        self.fuse = nn.Sequential(nn.Linear(z_dim + n_actions, 256), nn.ReLU())
        self.pi_head = _ortho(nn.Linear(256, n_actions), 0.01)
        self.v_head = _ortho(nn.Linear(256, 1), 1.0)
        self.discs = nn.ModuleList([Discriminator(z_dim, n_actions) for _ in range(n_disc)])

    def encode(self, obs):
        x = obs.float() / 255.0 if obs.dtype == torch.uint8 else obs
        return self.encoder(x)

    def heads(self, z, prev_action):
        h = self.fuse(torch.cat([z, F.one_hot(prev_action.long(), self.n_actions).float()], -1))
        return self.pi_head(h), self.v_head(h).squeeze(-1)

    def forward(self, obs, prev_action):
        z = self.encode(obs)
        logits, value = self.heads(z, prev_action)
        return logits, value, z

    @torch.no_grad()
    def act(self, obs, prev_action, greedy=False):
        logits, value, _ = self(obs, prev_action)
        dist = torch.distributions.Categorical(logits=logits)
        a = logits.argmax(-1) if greedy else dist.sample()
        return a, dist.log_prob(a), value


def build_model(cfg):
    return ActorCritic(cfg['n_actions'], cfg['encoder'], cfg['n_disc'])


class Policy:
    """Interface required by verify.py: .actions, .reset(), .act(obs) -> index into actions."""

    def __init__(self, model, actions, greedy=True, device='cpu'):
        self.model, self.actions, self.greedy = model.eval(), actions, greedy
        self.device = torch.device(device)
        self.prev_action = 0

    def reset(self):
        self.prev_action = 0

    @torch.no_grad()
    def act(self, obs):
        o = torch.as_tensor(obs, device=self.device).unsqueeze(0)
        p = torch.tensor([self.prev_action], device=self.device)
        a, _, _ = self.model.act(o, p, greedy=self.greedy)
        self.prev_action = int(a.item())
        return self.prev_action


def save_checkpoint(path, model, cfg, actions, extra=None):
    """Only tensors and plain Python types, so torch.load(weights_only=True) works."""
    blob = {'format': 'dcpg-v1', 'cfg': dict(cfg), 'actions': [list(a) for a in actions],
            'state_dict': model.state_dict()}
    if extra:
        blob['extra'] = extra
    torch.save(blob, path)


def load_checkpoint(path, device='cpu'):
    blob = torch.load(path, map_location=device, weights_only=True)
    model = build_model(blob['cfg']).to(device)
    model.load_state_dict(blob['state_dict'])
    return model, blob
