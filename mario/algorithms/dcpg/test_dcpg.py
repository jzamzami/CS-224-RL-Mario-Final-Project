"""Mock-environment smoke test with CPU and optional CUDA numerical checks."""
import sys
import types
import tempfile
from pathlib import Path
from argparse import Namespace
from unittest import TestCase
import numpy as np
import torch
from torch.distributions import Categorical, kl_divergence

# Use a mock for the course-specific nes-py dependency, only within this test.
mock = types.ModuleType('mario_env')
mock.DEVICE = 'cpu'
mock.COURSE_MOVEMENT = [['NOOP'], ['right'], ['right', 'A']]
mock.validate_actions = lambda actions: [list(a) for a in actions]
mock.seed_everything = lambda seed: (torch.manual_seed(seed), np.random.seed(seed))

class MockMario:
    def __init__(self):
        self.t = 0
        self.life = 3
    def reset(self, *, seed=None):
        self.t = 0
        self.life = 3
        return self.observation(), {}
    def observation(self):
        return np.full((4,64,84), self.t, dtype=np.uint8)
    def step(self, action):
        self.t += 1
        if self.t == 2:
            self.life -= 1
        return self.observation(), float(action + 1), False, self.t == 4, {}
    def close(self):
        pass
mock.current_life = lambda env: env.life
mock.make_env = lambda **kw: MockMario()
sys.modules['mario_env'] = mock

from dcpg import (DCPG, MarioActorCritic, MarioCollector, Rollout, RunningRewardNormalizer, _policy_kl,
                  load_dcpg_from_ddqn, save_dcpg_policy, train)
from agent import load_policy
from ddqn import MarioQNet


def check_policy_kl(device):
    old_dist = Categorical(logits=torch.zeros((1, 2), device=device))
    logits = torch.tensor([[0.0, 2.0]], device=device, requires_grad=True)
    new_dist = Categorical(logits=logits)
    expected = kl_divergence(old_dist, new_dist).mean()
    actual = _policy_kl(old_dist, new_dist)
    torch.testing.assert_close(actual, expected)
    expected_grad, = torch.autograd.grad(expected, logits, retain_graph=True)
    actual_grad, = torch.autograd.grad(actual, logits)
    torch.testing.assert_close(actual_grad, expected_grad)

    logits = torch.tensor([[0.0, -120.0]], device=device, requires_grad=True)
    new_dist = Categorical(logits=logits)
    assert new_dist.probs[0, 1] == 0
    loss = _policy_kl(old_dist, new_dist)
    loss.backward()
    torch.testing.assert_close(loss, loss.new_tensor(60 - np.log(2)))
    torch.testing.assert_close(logits.grad, logits.new_tensor([[0.5, -0.5]]))
    print(f'Policy KL value and gradient checks passed on {device}')


def check_reward_normalization():
    normalizer = RunningRewardNormalizer(2, gamma=0.5)
    first = normalizer.normalize([2, -4], [False, True])
    np.testing.assert_allclose(first, [2/3, -4/3], rtol=1e-4)
    np.testing.assert_array_equal(normalizer.discounted_returns, [0, -4])
    normalizer.normalize([3], [True])
    np.testing.assert_array_equal(normalizer.discounted_returns, [3, -4])
    last = normalizer.normalize([4, 8], [False, False])
    raw_returns = np.array([2, -4, 3, 5.5, 6])
    np.testing.assert_allclose(last, np.array([4, 8]) / raw_returns.std(), rtol=1e-4)
    np.testing.assert_allclose(normalizer.return_stats.count, 5.0001)
    np.testing.assert_array_equal(normalizer.discounted_returns, [0, 0])
    clipped = RunningRewardNormalizer(2, gamma=0.5).normalize([50, 50], [True, True])
    np.testing.assert_array_equal(clipped, [10, 10])

    rollout = Rollout(1, 'cpu')
    rollout.add_batch(torch.zeros(1, 4, 64, 84, dtype=torch.uint8),
                      [0], [0], [0], [2], [7], [0], [False], training_rewards=[1])
    rollout.finish(0.9, 0.95)
    assert rollout['rewards'].item() == 7
    assert rollout['returns'].item() == 1
    print('Running reward statistics, episode boundaries, clipping and raw reward storage passed')


def check_ddqn_warm_start(path, obs):
    actions = mock.COURSE_MOVEMENT[1:] + mock.COURSE_MOVEMENT[:1]
    input_dim = tuple(obs.shape[1:])
    online = MarioQNet(input_dim, len(actions)).online
    torch.save(dict(state_dim=input_dim, action_dim=len(actions), actions=actions,
                    online_state_dict=online.state_dict()), path)
    torch.manual_seed(24)
    fresh = MarioActorCritic(len(actions))
    torch.manual_seed(24)
    model, loaded_actions = load_dcpg_from_ddqn(path)

    assert loaded_actions == actions
    with torch.no_grad():
        prev_actions = torch.arange(len(obs)) % len(actions)
        previous = torch.nn.functional.one_hot(prev_actions, len(actions)).float()
        expected = online.head[:2](torch.cat((online.cnn(obs.float() / 255), previous), dim=1))
        torch.testing.assert_close(model.features(obs, prev_actions), expected, rtol=0, atol=0)
        for actual, original in zip(model.actor.parameters(), fresh.actor.parameters()):
            assert torch.equal(actual, original)
        for actual, original in zip(model.critic.parameters(), fresh.critic.parameters()):
            assert torch.equal(actual, original)
    assert all(parameter.requires_grad for parameter in model.parameters())
    print('DDQN warm start preserves features and action order with fresh, trainable DCPG heads')


def main():
    torch.set_num_threads(1)
    check_reward_normalization()
    check_policy_kl('cpu')
    if torch.cuda.is_available():
        check_policy_kl('cuda')
    torch.manual_seed(42)
    model = MarioActorCritic(3)
    obs = torch.zeros(4,4,64,84,dtype=torch.uint8)
    actor, critic = model(obs, torch.arange(4)%3)
    assert actor['dist'].probs.shape == (4,3)
    assert critic['value'].shape == (4,1)
    assert model.cnn(obs.float()).shape == (4,2560)
    print('CNN and actor/critic shapes passed')

    r = Rollout(2, 'cpu')
    x = np.zeros((4,64,84), np.uint8)
    r.add(x,0,1,0,2,3,4,False)
    r.add(x,0,1,0,5,7,0,False)
    r.finish(0.9, 0.95)
    assert torch.allclose(r.returns, torch.tensor([[6.6],[7.0]]))
    single = Rollout(1, 'cpu')
    single.add(x, 0, 1, 0, 2, 3, 4, False)
    single.finish(0.9, 0.95)
    assert torch.allclose(single.returns, torch.tensor([[6.6]]))
    assert torch.allclose(single.advantages, torch.tensor([[4.6]]))

    parallel = Rollout(5, 'cpu', num_envs=2)
    for rewards, trace in [([1, 10], [True, False]), ([2, 20], [False, True]), ([4], [False])]:
        zeros = torch.zeros(len(rewards))
        parallel.add_batch(torch.zeros((len(rewards), *x.shape), dtype=torch.uint8), zeros,
                           zeros, zeros, zeros, rewards, zeros, trace)
    parallel.finish(1, 1)
    torch.testing.assert_close(parallel['returns'].flatten(), torch.tensor([3., 10., 2., 20., 4.]))
    print('GAE terminal, truncation, singleton and independent trajectory checks passed')

    c = MarioCollector(['1-1'], mock.COURSE_MOVEMENT)
    alg = DCPG(model, 0.2, 2, 4, 0.01, lr=2.5e-4, eps=1e-5, max_grad_norm=.5,
               buffer_size=2, aux_epoch=2, aux_freq=2, aux_mini_batch_size=4,
               policy_dist_coef=1., value_dist_coef=1., device='cpu')
    r = c.collect(model, 8, 'cpu')
    assert r['next_values'][1].item() == 0 and r['continue_trace'][3].item() == 0
    assert torch.equal(r['prev_actions'][1:4], r['actions'][:3])
    assert r['prev_actions'][4].item() == 0
    with torch.no_grad():
        d = model(r['obs'],r['prev_actions'])[0]['dist']
        assert torch.allclose(d.log_prob(r['actions']).unsqueeze(1),r['log_probs'],atol=1e-6)
    before = model.actor.weight.detach().clone()
    metrics = alg.update(r)
    assert not metrics['aux_ran'] and not torch.equal(before, model.actor.weight)
    assert len(alg.buffer) == 1
    metrics = alg.update(c.collect(model, 8, 'cpu'))
    assert metrics['aux_ran'] and len(alg.buffer) == 2 and metrics['value_loss'] > 0
    assert all(np.isfinite(v) for v in metrics.values())
    metrics = alg.update(c.collect(model, 5, 'cpu'))
    assert not metrics['aux_ran'] and len(alg.buffer) == 2
    c.close()
    print('Rollouts, log probabilities, policy phase, auxiliary phase and partial batch passed')

    reordered_actions = mock.COURSE_MOVEMENT[1:] + mock.COURSE_MOVEMENT[:1]
    c = MarioCollector(['1-1'], reordered_actions)
    try:
        r = c.collect(model, 5, 'cpu')
        assert r['prev_actions'][0].item() == 2
        assert r['prev_actions'][4].item() == 2
    finally:
        c.close()

    c = MarioCollector(['1-1'], reordered_actions, num_envs=2, seed=3)
    normalizer = RunningRewardNormalizer(2, gamma=0.9)
    try:
        first = c.collect(model, 1, 'cpu', gamma=0.9, reward_normalizer=normalizer)
        r = c.collect(model, 8, 'cpu', gamma=0.9, reward_normalizer=normalizer)
        # Lane zero already advanced once, so the death and reset happen at different times.
        assert r['prev_actions'][:2].tolist() == [first['actions'][0].item(), 2]
        assert r['continue_trace'].flatten().tolist() == [0, 1, 1, 0, 0, 1, 1, 0]
        assert r['next_values'][0].item() == r['next_values'][3].item() == 0
        assert r['prev_actions'][6].item() == 2
        torch.testing.assert_close(r['rewards'].flatten(), r['actions'].float() + 1)
        assert not torch.equal(r['rewards'], r['training_rewards'])
        np.testing.assert_allclose(normalizer.return_stats.count, 9.0001)
        with torch.no_grad():
            dist = model(r['obs'], r['prev_actions'])[0]['dist']
            torch.testing.assert_close(dist.log_prob(r['actions']).unsqueeze(1), r['log_probs'])
            final_obs = torch.full((1, *x.shape), 4, dtype=torch.uint8)
            final_value = model.forward_critic(final_obs, r['actions'][4:5])['value'][0]
            torch.testing.assert_close(r['next_values'][4], final_value)
    finally:
        c.close()

    checks = TestCase()
    with tempfile.TemporaryDirectory() as d:
        p = Path(d)/'saved.pt'
        save_dcpg_policy(model,p,mock.COURSE_MOVEMENT)
        policy = load_policy(p)
        expected = model.act(x,0,deterministic=True)[0]
        assert policy.act(x) == expected
        assert policy.prev_action == expected
        policy.reset()
        assert policy.prev_action == 0

        with checks.assertRaisesRegex(ValueError, 'expects 3 actions but received 2'):
            save_dcpg_policy(model, p, reordered_actions[:2])
        checkpoint = torch.load(p, weights_only=True)
        bad_checkpoint = Path(d) / 'bad.pt'
        torch.save(dict(checkpoint, actions=checkpoint['actions'][:2]), bad_checkpoint)
        with checks.assertRaisesRegex(ValueError, 'expects 3 actions but received 2'):
            load_policy(bad_checkpoint)

        save_dcpg_policy(model, p, reordered_actions)
        policy = load_policy(p)
        assert policy.prev_action == 2
        assert policy.act(x) == model.act(x, 2, deterministic=True)[0]
        policy.reset()
        assert policy.prev_action == 2

        out = Path(d) / 'run'
        out.mkdir()
        args = Namespace(steps=19, num_envs=3, rollout_steps=3, aux_freq=2, snapshot_every=9,
                         seed=3, device='cpu', stages=['1-1'], full_game=False, out=out)
        train(args)
        rows = [line.split(',') for line in (out / 'training.csv').read_text().splitlines()[1:]]
        assert [(row[0], row[2]) for row in rows] == [('9', 'False'), ('18', 'True'), ('19', 'False')]
        assert type(load_policy(out / 'final.pt').act(x)) is int
        artifacts = {path.name: path.read_bytes() for path in out.iterdir()}
        with checks.assertRaisesRegex(FileExistsError, 'Choose a new or empty --out directory'):
            train(args)
        assert artifacts == {path.name: path.read_bytes() for path in out.iterdir()}
        with checks.assertRaisesRegex(ValueError, 'requires a course DDQN checkpoint'):
            load_dcpg_from_ddqn(p)
        check_ddqn_warm_start(Path(d) / 'ddqn.pt', obs)
    print('Checkpoint validation, reordered actions, exact-step training and output protection passed')

if __name__ == '__main__':
    main()
