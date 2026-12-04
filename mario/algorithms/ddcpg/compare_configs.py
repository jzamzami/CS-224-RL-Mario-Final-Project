"""Compare PPO / DDCPG (shared) / DDCPG (separate) across set-ups ((CNN vs ResNet) x number of parallel games).

CNN = the 3-layer CNN of the DDQN baseline (--encoder nature); ResNet = the paper's IMPALA ResNet (--encoder impala).

Colour = algorithm, line style = set-up. Default set-ups (1M steps, play-on from 1-1, seed 0):
    CNN, 32 games          runs_grid/nature32
    CNN, 8 games           runs_grid/nature8
    ResNet, 32 games       runs_grid/impala32
    ResNet, 8 games        runs_grid/impala8 + runs_impala8_1m   (PPO from the first, both DDCPGs seed 0 from the second)

Run on Ibex in the project folder:
    python compare_configs.py                      # seed 0 of everything
    python compare_configs.py --seeds all          # average over all seeds that exist
Outputs in results_grid/: one figure per metric (same numbering as analyze_results.py), grid_table.md / .csv
"""
import argparse
import glob
import os
import re
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

import analyze_results as ar

warnings.filterwarnings('ignore', category=RuntimeWarning)

DEFAULT_CONFIGS = [
    'CNN, 32 games=runs_grid/nature32',
    'CNN, 8 games=runs_grid/nature8',
    'ResNet, 32 games=runs_grid/impala32',
    'ResNet, 8 games=runs_grid/impala8+runs_impala8_1m',
]
ALGO_ORDER = ['ppo', 'ddcpg', 'dcpg_fi']
COLOURS = {'ppo': 'tab:green', 'ddcpg': 'tab:blue', 'dcpg_fi': 'tab:orange'}
STYLES = ['-', '--', '-.', (0, (1, 1.5))]


def wall_minutes(run_dir):
    """Training time of one run: config.json is written at the start, final.pt at the end."""
    a, b = os.path.join(run_dir, 'config.json'), os.path.join(run_dir, 'final.pt')
    if os.path.exists(a) and os.path.exists(b):
        return (os.path.getmtime(b) - os.path.getmtime(a)) / 60
    return np.nan


def collect(configs, seeds):
    """{(config, algo): [(seed, curve, best, minutes), ...]} for finished runs."""
    out = {}
    for spec in configs:
        name, folders = spec.split('=', 1)
        for folder in folders.split('+'):
            for d in sorted(glob.glob(os.path.join(folder, '*_s*'))):
                m = re.match(r'^(.*)_s(\d+)$', os.path.basename(d))
                if not m or not os.path.exists(os.path.join(d, 'final.pt')):
                    continue
                algo, seed = m.group(1), int(m.group(2))
                if algo not in ALGO_ORDER or (seeds is not None and seed not in seeds):
                    continue
                key = (name, algo)
                if any(s == seed for s, *_ in out.get(key, [])):
                    continue                       # same seed found twice: keep the first folder's
                curve, best = ar.load_run(folder, algo, seed)
                if curve is not None:
                    out.setdefault(key, []).append((seed, curve, best, wall_minutes(d)))
    return out


def mean_curve(curves, cols, grid, smooth):
    ys = []
    for df in curves:
        c = next((c for c in cols if c in df and df[c].notna().any()), None)
        if c is None:
            continue
        d = df[['steps', c]].dropna()
        if len(d) > 1:
            y = d[c].rolling(smooth, min_periods=1).mean() if smooth > 1 else d[c]
            ys.append(np.interp(grid, d['steps'], y, left=np.nan, right=np.nan))
    return np.nanmean(ys, 0) if ys else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--configs', nargs='+', default=DEFAULT_CONFIGS, help="'label=folder[+folder]' entries")
    p.add_argument('--seeds', default='0', help="'0', '0,1,2' or 'all'")
    p.add_argument('--out', default='results_grid')
    p.add_argument('--reference', default='pretrained.pt')
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    seeds = None if args.seeds == 'all' else {int(s) for s in args.seeds.split(',')}
    data = collect(args.configs, seeds)
    if not data:
        raise SystemExit('no finished runs found')
    cfg_names = [c.split('=', 1)[0] for c in args.configs]
    style = {n: STYLES[i % len(STYLES)] for i, n in enumerate(cfg_names)}

    ref = ar.verify_reference(args.reference) if args.reference and os.path.exists(args.reference) else None
    if ref:
        ref = ref + (ar.replay_distance(args.reference),)
        print(f'DDQN baseline {args.reference}: {ref[0]} stages, score {ref[1]}, distance {ref[2]}')

    def legends(ax, extra=None):
        h1 = [Line2D([], [], color=COLOURS[a], lw=2, label=ar.NAMES[a]) for a in ALGO_ORDER
              if any(k[1] == a for k in data)]
        h2 = [Line2D([], [], color='k', ls=style[n], lw=1.6, label=n) for n in cfg_names if any(k[0] == n for k in data)]
        if extra:
            h2.append(extra)
        ax.legend(handles=h1 + h2, fontsize=7, loc='upper left', ncol=2)

    top = min(df['steps'].max() for runs in data.values() for _, df, _, _ in runs)
    grid = np.linspace(0, top, 300)
    ref_line = Line2D([], [], color='grey', lw=1, label='DDQN baseline (pretrained.pt, 1M steps)') if ref else None

    # ----------------------------------------------------------- one figure per metric (all set-ups in it)
    panels = [('01_train_stages_per_episode.png', ('ep_clear',), 'Training: stages cleared per episode (from 1-1, 3 lives)',
               'stages per episode', 5, None),
              ('02_train_distance_per_episode.png', ('ep_dist', 'ep_x'),
               'Training: distance per episode (x, summed over stages)', 'distance (x)', 5, None),
              ('03_train_game_score_per_episode.png', ('ep_score',), 'Training: in-game score per episode',
               'game score', 5, None),
              ('05_verify_stages_during_training.png', ('eval_stages',), 'verify.py game during training: stages cleared',
               'stages cleared', 1, 0),
              ('06_verify_score_during_training.png', ('eval_score',), 'verify.py game during training: game score',
               'game score', 1, 1),
              ('07_verify_distance_during_training.png', ('eval_dist',), 'verify.py game during training: distance',
               'distance (x)', 1, 2),
              ('11_disc_wrong_actions_accepted.png', ('dyn_ood_actions',),
               'Forward discriminator: wrong actions accepted (of 7; paper Table 10)', 'wrong actions accepted', 1, None),
              ('15_critic_value_loss_ppo.png', ('v_loss',), 'Critic loss, PPO (every rollout)', 'value loss', 5, None),
              ('15_critic_value_loss_dcpg.png', ('aux_v_loss',), 'Critic loss, DCPG family (aux phases)', 'value loss', 1, None),
              ('16_policy_entropy.png', ('entropy',), 'Policy entropy (exploration)', 'entropy (nats)', 5, None)]
    n_seeds = sorted({len(r) for r in data.values()})
    for fname, cols, title, ylabel, smooth, ref_i in panels:
        fig, ax = plt.subplots(figsize=(9.5, 5.4))
        drawn = False
        for (name, algo), runs in data.items():
            curves = [r[1] for r in runs]
            if smooth == 1:                      # evaluations / aux phases: the logged points themselves
                pts = [df[['steps', c]].dropna().rename(columns={c: 'y'}) for df in curves
                       for c in [next((c for c in cols if c in df and df[c].notna().any()), None)] if c]
                if not pts:
                    continue
                g = pd.concat(pts).groupby('steps')['y'].mean()
                ax.plot(g.index / 1e6, g.values, color=COLOURS[algo], ls=style[name], marker='o', ms=3, lw=1.6)
            else:
                y = mean_curve(curves, cols, grid, smooth)
                if y is None:
                    continue
                ax.plot(grid / 1e6, y, color=COLOURS[algo], ls=style[name], lw=1.6)
            drawn = True
        if not drawn:
            plt.close(fig)
            continue
        if ref and ref_i is not None and pd.notna(ref[ref_i]):
            ax.axhline(ref[ref_i], color='grey', lw=1)
        ax.set_title(f'{title}\n(colour = algorithm, line style = set-up; seeds per line: '
                     f'{", ".join(map(str, n_seeds))})', fontsize=10)
        ax.set_xlabel('training steps (millions)')
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        legends(ax, ref_line if ref_i is not None else None)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, fname), dpi=150)
        plt.close(fig)

    # ----------------------------------------------------------- score during training (groupmate style)
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for (name, algo), runs in data.items():
        y = mean_curve([r[1] for r in runs], ('ep_return20', 'ep_return'), grid, 1)
        if y is not None:
            ax.plot(grid / 1e6, y, color=COLOURS[algo], ls=style[name], lw=1.8)
    ax.set_title('Score during training', fontsize=11)
    ax.set_xlabel('Environment steps (millions)')
    ax.set_ylabel('Score (mean return, last 20 episodes)')
    ax.grid(alpha=0.3)
    ax.spines[['top', 'right']].set_visible(False)
    legends(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, '04_train_return_last20.png'), dpi=150)

    # ----------------------------------------------------------- table
    rows = []
    for (name, algo), runs in data.items():
        for seed, df, best, minutes in runs:
            tail = df.tail(max(1, len(df) // 10))
            dcol = 'ep_dist' if 'ep_dist' in df and df['ep_dist'].notna().any() else 'ep_x'
            rcol = 'ep_return20' if 'ep_return20' in df and df['ep_return20'].notna().any() else 'ep_return'
            rows.append(dict(setup=name, algo=ar.NAMES[algo], seed=seed,
                             verify_stages=best[0] if best else np.nan, verify_score=best[1] if best else np.nan,
                             verify_distance=best[3] if best and len(best) > 3 else np.nan,
                             train_stages_per_ep=tail['ep_clear'].mean(), train_distance=tail[dcol].mean(),
                             train_return20=tail[rcol].mean(), minutes=minutes,
                             fps=df['fps'].dropna().iloc[-1] if 'fps' in df else np.nan))
    per = pd.DataFrame(rows)
    order = {n: i for i, n in enumerate(cfg_names)}
    aorder = {ar.NAMES[a]: i for i, a in enumerate(ALGO_ORDER)}
    agg = per.groupby(['setup', 'algo']).mean(numeric_only=True).reset_index()
    agg['n'] = per.groupby(['setup', 'algo']).size().values
    agg = agg.sort_values(['setup', 'algo'], key=lambda c: c.map(order) if c.name == 'setup' else c.map(aorder))
    agg.to_csv(os.path.join(args.out, 'grid_table.csv'), index=False)
    per.to_csv(os.path.join(args.out, 'grid_per_seed.csv'), index=False)

    lines = ['# Set-up comparison (1M steps, play-on from 1-1)', '',
             '| set-up | algorithm | seeds | verify.py stages | verify.py score | verify.py distance | '
             'training stages / episode | training distance / episode | training return (last 20 ep.) | '
             'minutes per run | steps / s |', '|---|---|---|---|---|---|---|---|---|---|---|']
    if ref:
        lines.append(f'| DDQN baseline (pretrained.pt) | DDQN | 1 | {ref[0]} | {ref[1]} | {ref[2]} | | | | | |')
    for _, r in agg.iterrows():
        lines.append(f"| {r['setup']} | {r['algo']} | {r['n']} | {r['verify_stages']:.2f} | {r['verify_score']:.0f} | "
                     f"{r['verify_distance']:.0f} | {r['train_stages_per_ep']:.2f} | {r['train_distance']:.0f} | "
                     f"{r['train_return20']:.0f} | {r['minutes']:.0f} | {r['fps']:.0f} |")
    open(os.path.join(args.out, 'grid_table.md'), 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))

    # ----------------------------------------------------------- grouped bars, one file per metric
    present = [n for n in cfg_names if n in set(agg['setup'])]
    width = 0.8 / len(ALGO_ORDER)
    for k, (fname, col, title, ylabel) in enumerate([
            ('08_best_verify_stages.png', 'verify_stages', 'verify.py: stages cleared', 'stages cleared'),
            ('09_best_verify_score.png', 'verify_score', 'verify.py: game score', 'game score'),
            ('10_best_verify_distance.png', 'verify_distance', 'verify.py: distance (x)', 'distance (x)'),
            ('17_training_time.png', 'minutes', 'Training time per run (wall clock)', 'minutes'),
            ('18_steps_per_second.png', 'fps', 'Training speed', 'steps per second')]):
        fig, ax = plt.subplots(figsize=(10, 4.8))
        for j, a in enumerate(ALGO_ORDER):
            sub = agg[agg['algo'] == ar.NAMES[a]].set_index('setup')
            xs = [i + (j - 1) * width for i, n in enumerate(present) if n in sub.index]
            vals = [sub.loc[n, col] for n in present if n in sub.index]
            ax.bar(xs, vals, width, color=COLOURS[a], label=ar.NAMES[a], alpha=0.85)
        if ref and k < 3 and pd.notna(ref[k]):
            ax.axhline(ref[k], color='grey', ls=':', lw=1.2, label=f'DDQN baseline: {ref[k]}')
        ax.set_xticks(range(len(present)))
        ax.set_xticklabels(present, fontsize=9)
        ax.set_title(title + (' (best checkpoint)' if k < 3 else ''), fontsize=11)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3, axis='y')
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, fname), dpi=150)
        plt.close(fig)
    print(f'\nSaved in {args.out}/: ' + ', '.join(sorted(f for f in os.listdir(args.out) if f.endswith('.png')))
          + ', grid_table.md, grid_table.csv, grid_per_seed.csv')


if __name__ == '__main__':
    main()
