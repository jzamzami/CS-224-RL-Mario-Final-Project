"""Train PPO / DCPG / DDCPG / DCPG+FI on the CS-224 Super Mario Bros environment.

Examples
  python dcpg_train.py --algo ddcpg                       # DDCPG, shared discriminator
  python dcpg_train.py --algo dcpg_fi                     # DCPG+FI, two discriminators
  python dcpg_train.py --algo ppo                         # baseline
  python dcpg_train.py --algo ddcpg --stages 1-1:2-4 --total-steps 5e6
Then
  python verify.py runs/ddcpg_s0/best.pt

Every --eval-every steps the policy plays exactly what verify.py plays (start at 1-1,
3 lives, greedy, CPU, unshaped env). The best checkpoint by (stages cleared, game
score) is kept as best.pt, so best.pt's verify.py result is known in advance.
"""
import argparse
import copy
import csv
import json
import os
import time
from collections import deque

import numpy as np
import torch

from dcpg_algos import ALGOS, Learner
from dcpg_envs import RewardNormalizer, VecEnv, parse_stages
from dcpg_model import OBS_SHAPE, Policy, build_model, load_checkpoint, save_checkpoint
from dcpg_storage import AuxBuffer, Rollout, compute_gae


def get_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--algo', default='ddcpg', choices=list(ALGOS))
    p.add_argument('--stages', default='all', help="training stages: 'all', '1-1,1-2', '1-1:2-4'")
    p.add_argument('--play-on', action='store_true',
                   help="every episode starts at 1-1 and plays on until game over, like train.py and verify.py "
                        "(--stages is then ignored)")
    p.add_argument('--total-steps', type=float, default=10e6, help='agent steps (1 step = 4 NES frames)')
    p.add_argument('--num-envs', type=int, default=16)
    p.add_argument('--num-workers', type=int, default=None, help='env processes (default: #CPUs)')
    p.add_argument('--num-steps', type=int, default=256, help='rollout length T per env')
    p.add_argument('--encoder', default='impala', choices=['impala', 'nature'])
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--init', default=None, help='continue from a dcpg checkpoint')
    # PPO
    p.add_argument('--gamma', type=float, default=0.999)   # paper's value; the set-up selection used --gamma 0.99
    p.add_argument('--gae-lambda', type=float, default=0.95)
    p.add_argument('--lr', type=float, default=5e-4)
    p.add_argument('--clip', type=float, default=0.2)
    p.add_argument('--ent-coef', type=float, default=0.01)
    p.add_argument('--vf-coef', type=float, default=0.5)
    p.add_argument('--max-grad-norm', type=float, default=0.5)
    p.add_argument('--num-minibatches', type=int, default=8)
    p.add_argument('--ppo-epochs', type=int, default=3, help='epochs per rollout for ppo')
    p.add_argument('--pi-epochs', type=int, default=1, help='Eπ for dcpg-family')
    # DCPG / DDCPG
    p.add_argument('--n-pi', type=int, default=32, help='Nπ: rollouts per auxiliary phase')
    p.add_argument('--aux-epochs', type=int, default=6, help='Eaux')
    p.add_argument('--aux-minibatches', type=int, default=16, help='minibatches per aux epoch per Nπ')
    p.add_argument('--beta-v', type=float, default=1.0)
    p.add_argument('--beta-pi', type=float, default=1.0)
    p.add_argument('--beta-f', type=float, default=1.0)
    p.add_argument('--eta', type=float, default=None, help='inverse-dynamics weight (default: paper value per algo)')
    # eval / io
    p.add_argument('--eval-every', type=float, default=250_000)
    p.add_argument('--out', default='runs')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--check-buffer', action='store_true', help='verify aux-buffer frame reconstruction')
    args = p.parse_args(argv)
    if args.eta is None:
        args.eta = ALGOS[args.algo]['eta']
    return args


def evaluate_like_verify(model, actions):
    """Exactly verify.py: CPU, greedy, start at 1-1, play until game over or 8-4 cleared."""
    from dcpg_eval import play_game_with_distance      # = mario_env.play_game + a passive distance counter
    from mario_env import seed_everything
    cpu_model = copy.deepcopy(model).cpu().eval()
    seed_everything(0)
    with torch.no_grad():
        return play_game_with_distance(Policy(cpu_model, actions, greedy=True), actions)


def main(argv=None):
    args = get_args(argv)
    from mario_env import COURSE_MOVEMENT, seed_everything
    seed_everything(args.seed)
    algo = ALGOS[args.algo]
    actions = [list(a) for a in COURSE_MOVEMENT]
    stages = parse_stages(args.stages)
    dev = torch.device(args.device)
    run = os.path.join(args.out, f'{args.algo}_s{args.seed}')
    os.makedirs(run, exist_ok=True)
    cfg = dict(n_actions=len(actions), encoder=args.encoder, n_disc=algo['n_disc'], algo=args.algo)
    json.dump(dict(vars(args), stages_list=stages, model_cfg=cfg), open(os.path.join(run, 'config.json'), 'w'), indent=2)

    model = build_model(cfg).to(dev)
    if args.init:
        src, _ = load_checkpoint(args.init, device=dev)
        missing = model.load_state_dict(src.state_dict(), strict=False)
        print('init from', args.init, missing)
    learner = Learner(model, algo, args, dev)
    T, N = args.num_steps, args.num_envs
    envs = VecEnv(stages, N, args.seed, actions, args.num_workers, play_on=args.play_on)
    ro = Rollout(T, N, OBS_SHAPE)
    buf = AuxBuffer(args.n_pi, T, N) if algo['phasic'] else None
    norm = RewardNormalizer(N, args.gamma)
    print(f'[{args.algo}] ' + ('play-on from 1-1' if args.play_on else f'{len(stages)} stages') + f', {N} envs, device={dev}, '
          f'params={sum(p.numel() for p in model.parameters()) / 1e6:.2f}M'
          + (f', aux buffer {buf.nbytes() / 2**30:.2f} GiB' if buf else ''), flush=True)

    obs, prev = envs.reset(), np.zeros(N, np.int64)
    recent, steps, it, t0, n_episodes = deque(maxlen=100), 0, 0, time.time(), 0
    next_eval, best_key, aux_stats = args.eval_every, (-1, -1, -1), {}
    log_f = open(os.path.join(run, 'progress.csv'), 'w', newline='')
    writer = None
    n_iters = int(args.total_steps // (T * N))

    for it in range(1, n_iters + 1):
        model.eval()
        for t in range(T):
            ro.obs[t], ro.prev[t] = obs, prev
            a, logp, v = model.act(torch.from_numpy(obs).to(dev), torch.from_numpy(prev).to(dev))
            a = a.cpu().numpy()
            obs, rew, done, infos = envs.step(a)
            ro.actions[t], ro.logp[t], ro.values[t] = a, logp.cpu().numpy(), v.cpu().numpy()
            ro.rewards[t], ro.dones[t] = norm(rew, done), done
            prev = np.where(done, 0, a)
            new_eps = [i['episode'] for i in infos if 'episode' in i]
            recent.extend(new_eps)
            n_episodes += len(new_eps)
        ro.obs[T], ro.prev[T] = obs, prev
        _, _, v = model.act(torch.from_numpy(obs).to(dev), torch.from_numpy(prev).to(dev))
        ro.values[T] = v.cpu().numpy()
        model.train()
        steps += T * N
        adv, ret = compute_gae(ro.rewards, ro.values, ro.dones, args.gamma, args.gae_lambda)

        stats = learner.policy_phase(ro, adv, ret)
        did_aux = False
        if buf is not None:
            buf.add(ro, ret)
            if args.check_buffer:
                assert buf.check_reconstruction(ro, buf.size - 1), 'aux buffer reconstruction mismatch'
            if buf.full:
                ta = time.time()
                aux_stats = learner.aux_phase(buf)
                aux_stats['aux_seconds'] = time.time() - ta
                buf.clear()
                did_aux = True

        row = dict(iter=it, steps=steps, fps=round(steps / (time.time() - t0), 1), aux=int(did_aux))
        if recent:
            last20 = list(recent)[-20:]
            row.update(ep_return20=np.mean([e['r'] for e in last20]), episodes=n_episodes)
            row.update(ep_return=np.mean([e['r'] for e in recent]), ep_x=np.mean([e['x'] for e in recent]),
                       ep_clear=np.mean([e['clear'] for e in recent]), ep_len=np.mean([e['l'] for e in recent]),
                       ep_dist=np.mean([e.get('dist', e['x']) for e in recent]),
                       ep_score=np.mean([e.get('score', 0) for e in recent]))
        row.update(stats)
        if did_aux:
            row.update(aux_stats)
        if steps >= next_eval or it == n_iters:
            next_eval += args.eval_every
            res = evaluate_like_verify(model, actions)
            seed_everything(args.seed * 1000 + it)   # evaluation reseeds with 0; give each seed its own stream again
            row.update(eval_stages=res['stages_cleared'], eval_score=res['game_score'],
                       eval_last=res['last_stage'], eval_max_x=res['max_x'], eval_dist=res['distance'])
            save_checkpoint(os.path.join(run, 'latest.pt'), model, cfg, actions, {'steps': steps})
            key = (res['stages_cleared'], res['game_score'], res['max_x'])
            if key > best_key:
                best_key = key
                save_checkpoint(os.path.join(run, 'best.pt'), model, cfg, actions,
                                {'steps': steps, 'stages_cleared': key[0], 'game_score': key[1], 'max_x': key[2],
                                 'distance': res['distance']})
        print(' '.join(f'{k}={v:.4g}' if isinstance(v, float) else f'{k}={v}' for k, v in row.items()), flush=True)
        if writer is None:
            fields = ['iter', 'steps', 'fps', 'aux', 'episodes', 'ep_return20', 'ep_return', 'ep_score', 'ep_dist',
                      'ep_x', 'ep_clear', 'ep_len', 'eval_stages', 'eval_score', 'eval_dist', 'eval_last', 'eval_max_x',
                      'pi_loss', 'entropy', 'approx_kl', 'v_loss', 'value_reg', 'aux_v_loss', 'aux_kl',
                      'dyn_loss', 'dyn_pos_acc', 'dyn_fwd_neg_acc', 'dyn_inv_neg_acc', 'dyn_ood_actions',
                      'aux_seconds']
            writer = csv.DictWriter(log_f, fieldnames=fields, extrasaction='ignore')
            writer.writeheader()
        writer.writerow(row)
        log_f.flush()

    save_checkpoint(os.path.join(run, 'final.pt'), model, cfg, actions, {'steps': steps})
    envs.close()
    print(f'done: best verify result {best_key[0]} stages, score {best_key[1]}, x {best_key[2]} -> {run}/best.pt', flush=True)


if __name__ == '__main__':
    main()
