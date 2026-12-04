"""Pack the results of finished runs into ONE file, to send to someone who combines everyone's runs in one plot.

    python export_results.py runs_n8_5m_g999                        # -> runs_n8_5m_g999_results.pt + 2 CSV files
    python export_results.py runs_n8_5m_g999 --out my_results       # -> my_results.pt, my_results_curves.csv, ...
    python export_results.py runs_n8_5m_g999 --with-weights         # also put the best networks inside (bigger file)
    python export_results.py runs_n8_5m_g999 --show-seeds           # label runs by their seed instead of run 1, 2, 3

Runs are labelled run 1, 2, 3, ... within each method (the seed numbers are left out of the file by default).

Writes:
  <out>.pt              everything below in one file (Python dict, loads with torch.load)
  <out>_curves.csv      every logged row of every run (training curves + test games during training)
  <out>_summary.csv     one row per run: settings + verify.py result of its best checkpoint

Contents of <out>.pt:
  {'format': 'mario-results-v1',
   'baseline': {'name', 'stages', 'score', 'distance'},              # course DDQN pretrained.pt through verify.py
   'runs': [ {'algo': 'ddcpg', 'method': 'DDCPG (shared)', 'run': 1,
              'settings': {...every training setting from config.json...},
              'best': {'stages', 'score', 'distance', 'max_x', 'steps'},   # verify.py game of best.pt
              'curve': {'steps': [...], 'ep_dist': [...], 'ep_score': [...], 'ep_clear': [...], ...},
              'weights': state_dict of best.pt (only with --with-weights)}, ...]}

Columns of 'curve' (from progress.csv; NaN where not logged on that row):
  steps          training steps so far (x-axis)
  ep_clear       training: stages cleared per episode        ep_dist   training: distance per episode
  ep_score       training: in-game score per episode         ep_return / ep_return20: training return
  eval_stages, eval_score, eval_dist   verify.py game played during training (only on test rows)
  dyn_ood_actions, dyn_pos_acc, ...    discriminator statistics (DDCPG only, aux-phase rows)

Loading it (the person who combines the plots):
    import torch, pandas as pd, matplotlib.pyplot as plt
    d = torch.load('runs_n8_5m_g999_results.pt', weights_only=False)
    for r in d['runs']:
        c = pd.DataFrame(r['curve'])
        c = c.dropna(subset=['ep_dist'])
        plt.plot(c['steps'] / 1e6, c['ep_dist'].rolling(5, min_periods=1).mean(), label=f"{r['method']} run {r['run']}")
    plt.axhline(d['baseline']['distance'], ls=':', color='k', label=d['baseline']['name'])
    plt.xlabel('training steps (millions)'); plt.ylabel('distance per episode'); plt.legend(); plt.show()
"""
import argparse
import glob
import json
import math
import os
import re

import torch

NAMES = {'ppo': 'PPO', 'dcpg': 'DCPG', 'ddcpg': 'DDCPG (shared)', 'dcpg_fi': 'DDCPG (separate)',
         'ddcpg_shared': 'DDCPG (shared)', 'ddcpg_separate': 'DDCPG (separate)'}
# The course DDQN baseline through verify.py (CPU, seed 0; deterministic): checked with verify.py on pretrained.pt.
BASELINE = dict(name='DDQN baseline (pretrained.pt, 1M steps)', stages=2, score=38650, distance=7087)


def number(v):
    """CSV cell -> float (NaN if empty), so the file needs no pandas to load."""
    try:
        return float(v)
    except (TypeError, ValueError):
        return math.nan


def read_curve(path):
    import csv
    with open(path) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {}
    return {k: [number(r.get(k)) for r in rows] for k in rows[0]}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('folders', nargs='+', help='folders holding <algo>_s<seed> runs')
    p.add_argument('--out', default=None, help='output name without extension (default: <first folder>_results)')
    p.add_argument('--with-weights', action='store_true', help='also store the best.pt network of each run')
    p.add_argument('--include-running', action='store_true', help='also export runs that have no final.pt yet')
    p.add_argument('--show-seeds', action='store_true', help='keep the seed numbers (default: runs numbered 1, 2, 3)')
    args = p.parse_args()
    out = args.out or os.path.basename(os.path.normpath(args.folders[0])) + '_results'

    runs = []
    for folder in args.folders:
        for d in sorted(glob.glob(os.path.join(folder, '*_s*'))):
            m = re.match(r'^(.*)_s(\d+)$', os.path.basename(d))
            if not m or not os.path.exists(os.path.join(d, 'progress.csv')):
                continue
            finished = os.path.exists(os.path.join(d, 'final.pt'))
            if not finished and not args.include_running:
                print(f'skipping {d}: not finished (add --include-running to export it anyway)')
                continue
            algo, seed = m.group(1), int(m.group(2))
            try:
                settings = json.load(open(os.path.join(d, 'config.json')))
            except Exception:
                settings = {}
            curve = read_curve(os.path.join(d, 'progress.csv'))
            best, weights = {}, None
            bp = os.path.join(d, 'best.pt')
            if os.path.exists(bp):
                blob = torch.load(bp, map_location='cpu', weights_only=True)
                ex = blob.get('extra', {})
                best = dict(stages=ex.get('stages_cleared'), score=ex.get('game_score'), max_x=ex.get('max_x'),
                            distance=ex.get('distance'), steps=ex.get('steps'))
                cache = os.path.join(d, 'best_verify_distance.json')      # written by analyze_results.py
                if best['distance'] is None and os.path.exists(cache):
                    best['distance'] = json.load(open(cache)).get('distance')
                if args.with_weights:
                    weights = {k: v for k, v in blob.items() if k != 'extra'}
            if args.show_seeds:
                run = dict(algo=algo, method=NAMES.get(algo, algo), run=seed, seed=seed, folder=d)
            else:
                settings = {k: v for k, v in settings.items() if k not in ('seed', 'out', 'init')}
                run = dict(algo=algo, method=NAMES.get(algo, algo),
                           run=1 + sum(r['algo'] == algo for r in runs))
            run.update(finished=finished, settings=settings, best=best, curve=curve)
            if weights is not None:
                run['weights'] = weights
            runs.append(run)
            n = len(curve.get('steps', []))
            last = int(max(curve['steps'])) if n else 0
            print(f"{NAMES.get(algo, algo)} run {run['run']}: gamma {settings.get('gamma')}, "
                  f"{last / 1e6:.2f}M steps, verify.py best: {best.get('stages')} stages, score {best.get('score')}, "
                  f"distance {best.get('distance')}" + ('' if finished else '  [STILL RUNNING]'))
    if not runs:
        raise SystemExit('no runs found')

    torch.save(dict(format='mario-results-v1', baseline=BASELINE, runs=runs), out + '.pt')

    import csv
    cols = sorted({k for r in runs for k in r['curve']}, key=lambda k: (k != 'steps', k))
    with open(out + '_curves.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['method', 'algo', 'run'] + cols)
        for r in runs:
            for i in range(len(r['curve'].get('steps', []))):
                w.writerow([r['method'], r['algo'], r['run']] + [r['curve'].get(c, [math.nan] * (i + 1))[i] for c in cols])
    keys = ['gamma', 'encoder', 'num_envs', 'total_steps', 'eval_every', 'play_on', 'lr', 'n_pi', 'pi_epochs', 'aux_epochs']
    with open(out + '_summary.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['method', 'algo', 'run', 'finished'] + keys +
                   ['verify_stages', 'verify_score', 'verify_distance', 'best_at_steps'])
        w.writerow([BASELINE['name'], 'ddqn', '', True] + [''] * len(keys) +
                   [BASELINE['stages'], BASELINE['score'], BASELINE['distance'], 1_000_000])
        for r in runs:
            b = r['best']
            w.writerow([r['method'], r['algo'], r['run'], r['finished']] + [r['settings'].get(k) for k in keys] +
                       [b.get('stages'), b.get('score'), b.get('distance'), b.get('steps')])
    size = os.path.getsize(out + '.pt') / 1e6
    print(f'\nwrote {out}.pt ({size:.1f} MB, {len(runs)} runs), {out}_curves.csv, {out}_summary.csv')


if __name__ == '__main__':
    main()
