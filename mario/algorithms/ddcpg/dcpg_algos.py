"""PPO, DCPG, DDCPG (shared discriminator) and DCPG+FI (separate discriminators).

Notation (Moon et al., NeurIPS 2022):
  Jπ   PPO clipped surrogate + entropy bonus
  JV   ½ (V(s) − R̂)²                         value objective
  CV   ½ (V(s) − V_old(s))²                   value regulariser   (DCPG policy phase)
  Cπ   KL(π_old(·|s) ‖ π(·|s))                policy regulariser  (aux phase)
  Jf   dynamics objective on f(z, a, z')                           (aux phase)

| algo     | policy phase (every rollout)   | aux phase (every Nπ rollouts, on buffer B)      |
|----------|--------------------------------|-------------------------------------------------|
| ppo      | Jπ + c·JV, 3 epochs            | —                                               |
| dcpg     | Jπ + βV·CV, 1 epoch            | JV + βπ·Cπ, 6 epochs                            |
| ddcpg    | same as dcpg                   | JV + βπ·Cπ + βf·[fwd + η·inv]   ONE disc  f      |
| dcpg_fi  | same as dcpg                   | JV + βπ·Cπ + βf·[fwd(f) + η·(pos+inv)(f̃)] TWO   |
| dcpg_f   | same as dcpg                   | ... forward negatives only                      |
| dcpg_i   | same as dcpg                   | ... inverse negatives only                      |
"""
import numpy as np
import torch
import torch.nn.functional as F

ALGOS = {
    'ppo':     dict(phasic=False, dyn=None,  n_disc=0, eta=0.0),
    'dcpg':    dict(phasic=True,  dyn=None,  n_disc=0, eta=0.0),
    'ddcpg':   dict(phasic=True,  dyn='fi',  n_disc=1, eta=0.5),   # paper: η = 0.5
    'dcpg_fi': dict(phasic=True,  dyn='fi2', n_disc=2, eta=1.0),   # paper: η = 1.0
    'dcpg_f':  dict(phasic=True,  dyn='f',   n_disc=1, eta=0.0),
    'dcpg_i':  dict(phasic=True,  dyn='i',   n_disc=1, eta=0.0),
}


def kl_categorical(old_logits, new_logits):
    old_logp, new_logp = F.log_softmax(old_logits, -1), F.log_softmax(new_logits, -1)
    return (old_logp.exp() * (old_logp - new_logp)).sum(-1)


def dynamics_loss(discs, z, a, z_next, n_actions, mode, eta):
    """Negative of Jf (a loss to minimise), plus accuracy stats.

    Positives:          (s, a, s')            -> label 1
    Forward negatives:  (s, a, ŝ')  ŝ' = another transition's next state  -> label 0
    Inverse negatives:  (s, â, s')  â ~ U(A \\ {a})                        -> label 0
    """
    bce = F.binary_cross_entropy_with_logits
    f = discs[0]
    B = z.shape[0]
    pos = f(z, a, z_next)
    loss = bce(pos, torch.ones_like(pos))
    stats = {'dyn_pos_acc': (pos > 0).float().mean().item()}
    if mode in ('f', 'fi', 'fi2') and B > 1:
        z_neg = torch.roll(z_next, int(torch.randint(1, B, (1,))), 0)   # minibatch is shuffled
        neg_f = f(z, a, z_neg)
        loss = loss + bce(neg_f, torch.zeros_like(neg_f))
        stats['dyn_fwd_neg_acc'] = (neg_f < 0).float().mean().item()
    if mode in ('i', 'fi', 'fi2'):
        a_neg = (a + torch.randint(1, n_actions, a.shape, device=a.device)) % n_actions
        if mode == 'i':                      # inverse only, same disc, weight 1
            neg_i = f(z, a_neg, z_next)
            loss = loss + bce(neg_i, torch.zeros_like(neg_i))
        elif mode == 'fi':                   # DDCPG: SAME discriminator, weight η
            neg_i = f(z, a_neg, z_next)
            loss = loss + eta * bce(neg_i, torch.zeros_like(neg_i))
        else:                                # DCPG+FI: SECOND discriminator f̃ with its own positives
            g = discs[1]
            pos2, neg_i = g(z, a, z_next), g(z, a_neg, z_next)
            loss = loss + eta * (bce(pos2, torch.ones_like(pos2)) + bce(neg_i, torch.zeros_like(neg_i)))
        stats['dyn_inv_neg_acc'] = (neg_i < 0).float().mean().item()
    return loss, stats


@torch.no_grad()
def ood_actions(disc, z, a, z_next, n_actions):
    """Paper Table 10: number of wrong actions the forward discriminator accepts as valid."""
    cnt = torch.zeros(z.shape[0], device=z.device)
    for k in range(n_actions):
        ak = torch.full_like(a, k)
        cnt += ((torch.sigmoid(disc(z, ak, z_next)) > 0.5) & (ak != a)).float()
    return cnt.mean().item()


class Learner:
    def __init__(self, model, algo_cfg, args, device):
        self.m, self.cfg, self.a, self.dev = model, algo_cfg, args, device
        self.opt_pi = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)
        self.opt_aux = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)

    def _step(self, opt, loss):
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if self.a.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(self.m.parameters(), self.a.max_grad_norm)
        opt.step()

    # ---------------------------------------------------------------- policy phase
    def policy_phase(self, ro, adv, returns):
        a, dev, m, cfg = self.a, self.dev, self.m, self.cfg
        T, N = ro.T, ro.N
        flat = lambda x: torch.from_numpy(np.ascontiguousarray(x[:T]).reshape(T * N, *x.shape[2:]))
        obs, prev, acts, old_logp, v_old = (flat(ro.obs), flat(ro.prev), flat(ro.actions),
                                            flat(ro.logp), flat(ro.values))
        adv = torch.from_numpy(adv.reshape(-1))
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        ret = torch.from_numpy(returns.reshape(-1))
        B = T * N
        mb = B // a.num_minibatches
        epochs = a.ppo_epochs if not cfg['phasic'] else a.pi_epochs
        logs = []
        for _ in range(epochs):
            perm = torch.randperm(B)
            for s in range(0, B - mb + 1, mb):
                idx = perm[s:s + mb]
                logits, v, _ = m(obs[idx].to(dev), prev[idx].to(dev))
                dist = torch.distributions.Categorical(logits=logits)
                logp = dist.log_prob(acts[idx].to(dev))
                ratio = torch.exp(logp - old_logp[idx].to(dev))
                A = adv[idx].to(dev)
                pg = -torch.min(ratio * A, ratio.clamp(1 - a.clip, 1 + a.clip) * A).mean()
                ent = dist.entropy().mean()
                loss = pg - a.ent_coef * ent
                log = {'pi_loss': pg.item(), 'entropy': ent.item(),
                       'approx_kl': (old_logp[idx].to(dev) - logp).mean().item()}
                if cfg['phasic']:     # DCPG: keep the critic where it was (CV)
                    cv = 0.5 * (v - v_old[idx].to(dev)).pow(2).mean()
                    loss = loss + a.beta_v * cv
                    log['value_reg'] = cv.item()
                else:                 # PPO: train the critic now (JV)
                    vl = 0.5 * (v - ret[idx].to(dev)).pow(2).mean()
                    loss = loss + a.vf_coef * vl
                    log['v_loss'] = vl.item()
                self._step(self.opt_pi, loss)
                logs.append(log)
        return {k: float(np.mean([l[k] for l in logs])) for k in logs[0]}

    # ---------------------------------------------------------------- aux phase
    @torch.no_grad()
    def _old_logits(self, buf):
        out, n = [], buf.num_transitions()
        for s in range(0, n, 1024):
            i, t, e = buf.unflat(torch.arange(s, min(n, s + 1024)))
            logits, _, _ = self.m(buf.obs(i, t, e).to(self.dev), buf.prev[i, t, e].to(self.dev))
            out.append(logits.cpu())
        buf.old_logits = torch.cat(out)

    def aux_phase(self, buf):
        a, dev, m, cfg = self.a, self.dev, self.m, self.cfg
        self._old_logits(buf)
        n = buf.num_transitions()
        mb = max(2, n // (a.aux_minibatches * buf.size))
        logs = []
        for _ in range(a.aux_epochs):
            perm = torch.randperm(n)
            for s in range(0, n - mb + 1, mb):
                flat = perm[s:s + mb]
                i, t, e = buf.unflat(flat)
                logits, v, z = m(buf.obs(i, t, e).to(dev), buf.prev[i, t, e].to(dev))
                kl = kl_categorical(buf.old_logits[flat].to(dev), logits).mean()
                vl = 0.5 * (v - buf.returns[i, t, e].to(dev)).pow(2).mean()   # delayed critic update
                loss = vl + a.beta_pi * kl
                log = {'aux_v_loss': vl.item(), 'aux_kl': kl.item()}
                if cfg['dyn'] is not None:
                    valid = ~buf.dones[i, t, e]          # s_{t+1} must be in the same episode
                    if valid.sum() > 1:
                        vm = valid.to(dev)
                        z_next = m.encode(buf.obs(i[valid], t[valid] + 1, e[valid]).to(dev))
                        dl, ds = dynamics_loss(m.discs, z[vm], buf.actions[i, t, e].to(dev)[vm],
                                               z_next, m.n_actions, cfg['dyn'], a.eta)
                        loss = loss + a.beta_f * dl
                        log['dyn_loss'] = dl.item()
                        log.update(ds)
                self._step(self.opt_aux, loss)
                logs.append(log)
        out = {k: float(np.mean([l[k] for l in logs if k in l])) for k in {k for l in logs for k in l}}
        if cfg['dyn'] is not None:
            out['dyn_ood_actions'] = self._ood_probe(buf)
        return out

    @torch.no_grad()
    def _ood_probe(self, buf, n=512):
        flat = torch.randperm(buf.num_transitions())[:n]
        i, t, e = buf.unflat(flat)
        valid = ~buf.dones[i, t, e]
        if valid.sum() < 2:
            return float('nan')
        i, t, e = i[valid], t[valid], e[valid]
        z = self.m.encode(buf.obs(i, t, e).to(self.dev))
        zn = self.m.encode(buf.obs(i, t + 1, e).to(self.dev))
        return ood_actions(self.m.discs[0], z, buf.actions[i, t, e].to(self.dev), zn, self.m.n_actions)
