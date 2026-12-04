"""Summarise finished runs for the report: curves (mean over seeds, min-max band),
a results table, and which method is best.

Run on Ibex inside the project folder, after the jobs are done:
    source .venv/bin/activate
    python analyze_results.py                      # reads runs_nature/ (+ runs/ for the 20M IMPALA PPO)
    python analyze_results.py --runs runs_playon --extra --out results_playon     # play-on experiment
Outputs in <out>/ : one figure per metric (numbered, see FIGURES at the end of this docstring), plus
results_table.md (table + verdict), results_table.csv, results_per_seed.csv

FIGURES (each its own PNG; a figure is skipped when no run logged that metric)
  00_overview_stages.png              training stages/episode + verify.py stages (two panels, as before)
  01_train_stages_per_episode.png     training: stages cleared per episode (random-stage mode: flag rate)
  02_train_distance_per_episode.png   training: distance per episode (x summed over stages)
  03_train_game_score_per_episode.png training: in-game score per episode (runs logged since distance tracking)
  04_train_return_last20.png          training: mean return of the last 20 episodes, +-1 std (groupmate's figure)
  05_verify_stages_during_training.png  verify.py game at every evaluation: stages cleared
  06_verify_score_during_training.png   ... game score
  07_verify_distance_during_training.png ... distance (runs logged since distance tracking)
  08_best_verify_stages.png           best checkpoint (= what verify.py prints): stages, per seed + mean
  09_best_verify_score.png            ... game score
  10_best_verify_distance.png         ... distance
  11_disc_wrong_actions_accepted.png  paper Table 10: wrong actions the forward discriminator accepts (of 7)
  12_disc_acc_real.png                discriminator accuracy on real transitions
  13_disc_acc_wrong_next_state.png    ... on forward negatives (wrong next screen)
  14_disc_acc_wrong_action.png        ... on inverse negatives (wrong action)
  15_critic_value_loss.png            critic error: PPO every rollout, DCPG family in each aux phase (delayed critic)
  16_policy_entropy.png               exploration: entropy of the policy
  17_training_time.png                minutes per run (wall clock)

The course baseline (pretrained.pt, the professor's DDQN) is run through verify.py itself and shown as a
reference line and table row (--reference '' turns this off).

It reads, for every run <runs>/partA/<algo>_s<seed> and <runs>/partB/<algo>_s<seed>:
  * progress.csv  (part B steps are shifted to follow part A, so curves span the whole run)
  * best.pt       (its stored verify.py result: stages cleared, game score, furthest x -
                   identical to what verify.py prints, because training evaluates exactly like it)
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys

import warnings

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
warnings.filterwarnings('ignore', category=RuntimeWarning)   # empty slices where a seed has no point yet
import matplotlib.pyplot as plt

NAMES = {'ppo': 'PPO', 'dcpg': 'DCPG', 'ddcpg': 'DDCPG (shared)',
         'dcpg_fi': 'DDCPG (separate)', 'dcpg_f': 'DCPG+F', 'dcpg_i': 'DCPG+I',
         'ddqn': 'DDQN (course code, same budget)'}
PLAY_ON = False      # set in main(): True when the runs start every episode at 1-1 and play on


def read_verify(run_dir):
    """verify.py result stored with best.pt (dcpg checkpoints: in 'extra'; DDQN runs: best_verify.json)."""
    js = os.path.join(run_dir, 'best_verify.json')
    if os.path.exists(js):
        ex = json.load(open(js))
    else:
        bp = os.path.join(run_dir, 'best.pt')
        if not os.path.exists(bp):
            return None
        try:
            ex = torch.load(bp, map_location='cpu', weights_only=True).get('extra', {})
        except Exception:
            return None
    return ex.get('stages_cleared', 0), ex.get('game_score', 0), ex.get('max_x', 0)


def replay_distance(ckpt):
    """Total distance of verify.py's game for a checkpoint: replays it with dcpg_eval.py (same game, CPU, seed 0)."""
    cache = os.path.splitext(ckpt)[0] + '_verify_distance.json'
    if os.path.exists(cache):
        try:
            return json.load(open(cache))['distance']
        except Exception:
            pass
    if not os.path.exists('dcpg_eval.py'):
        return np.nan
    out = subprocess.run([sys.executable, 'dcpg_eval.py', ckpt], capture_output=True, text=True).stdout.strip()
    try:
        res = json.loads(out.splitlines()[-1])
    except Exception:
        print(f'could not replay {ckpt} for its distance')
        return np.nan
    try:
        json.dump(res, open(cache, 'w'))
    except Exception:
        pass
    return res['distance']


def best_distance(run_dir):
    """Distance of the best checkpoint's verify.py game: stored with best.pt by newer runs, else replayed once."""
    try:
        ex = torch.load(os.path.join(run_dir, 'best.pt'), map_location='cpu', weights_only=True).get('extra', {})
        if 'distance' in ex:
            return ex['distance']
    except Exception:
        pass
    return replay_distance(os.path.join(run_dir, 'best.pt'))


def run_is_play_on(run_dir):
    try:
        return bool(json.load(open(os.path.join(run_dir, 'config.json'))).get('play_on', False))
    except Exception:
        return False


def verify_reference(path):
    """Run the professor's verify.py on a checkpoint (e.g. pretrained.pt) and parse its two lines."""
    out = subprocess.run([sys.executable, 'verify.py', path], capture_output=True, text=True).stdout
    st = re.search(r'STAGES CLEARED:\s*(\d+)', out)
    sc = re.search(r'GAME SCORE:\s*(\d+)', out)
    if not (st and sc):
        print(f'could not run verify.py on {path}; no baseline reference shown')
        return None
    return int(st.group(1)), int(sc.group(1))


def run_minutes(root, algo, seed):
    """Wall-clock training time: config.json is written when a run starts, final.pt when it ends."""
    total = 0.0
    for part in ('partA', 'partB', ''):
        d = os.path.join(root, part, f'{algo}_s{seed}') if part else os.path.join(root, f'{algo}_s{seed}')
        a, b = os.path.join(d, 'config.json'), os.path.join(d, 'final.pt')
        if os.path.exists(a) and os.path.exists(b):
            total += (os.path.getmtime(b) - os.path.getmtime(a)) / 60
    return total or np.nan


def load_run(root, algo, seed):
    """Concatenate part A and part B of one run; return (curve DataFrame, best verify tuple)."""
    parts, offset, best = [], 0, None
    for part in ('partA', 'partB', ''):
        d = os.path.join(root, part, f'{algo}_s{seed}') if part else os.path.join(root, f'{algo}_s{seed}')
        csv = os.path.join(d, 'progress.csv')
        if not os.path.exists(csv):
            continue
        try:
            df = pd.read_csv(csv)
        except pd.errors.EmptyDataError:      # run just started, nothing logged yet
            continue
        if df.empty:
            continue
        df['steps'] = df['steps'] + offset
        df['part'] = part or 'single'
        offset = int(df['steps'].max())
        parts.append(df)
        key = read_verify(d)
        if key is not None and (best is None or key > best):
            best, best_dir = key, d
    if not parts:
        return None, None
    if best is not None:
        best = best + (best_distance(best_dir),)
    out = pd.concat(parts, ignore_index=True)
    out.attrs['minutes'] = run_minutes(root, algo, seed)
    return out, best


INCLUDE_RUNNING = False


def discover(root, label_suffix=''):
    runs = {}
    for d in glob.glob(os.path.join(root, '**', '*_s*'), recursive=True):
        m = re.match(r'(.+)_s(\d+)$', os.path.basename(d))
        if m and os.path.exists(os.path.join(d, 'progress.csv')):
            runs.setdefault(m.group(1), set()).add(int(m.group(2)))
    out = {}
    for algo, seeds in runs.items():
        label = NAMES.get(algo, algo) + label_suffix
        done = []
        for s in sorted(seeds):
            finished = any(os.path.exists(os.path.join(root, part, f'{algo}_s{s}', 'final.pt'))
                           for part in ('partB', ''))
            if not finished and not INCLUDE_RUNNING:
                print(f'skipping {algo} seed {s} in {root}: still running (no final.pt yet; '
                      f'add --include-running to plot it up to its current step)')
                continue
            if not finished:
                print(f'including {algo} seed {s} in {root}: STILL RUNNING, plotted up to its current step')
            curve, best = load_run(root, algo, s)
            if curve is not None:
                done.append((s, curve, best))
        if done:
            out[label] = done
    return out


def _cols(col):
    return col if isinstance(col, tuple) else (col,)


def _first_col(df, col):
    return next((c for c in _cols(col) if c in df and df[c].notna().any()), None)


def band(curves, col, grid, smooth=5):
    """Mean / min / max over seeds of a training curve (rolling mean of `smooth` log rows), on a common grid."""
    ys = []
    for df in curves:
        c = _first_col(df, col)
        if c is None:
            continue
        d = df[['steps', c]].dropna()
        if len(d) > 1:
            y = d[c].rolling(smooth, min_periods=1).mean() if smooth > 1 else d[c]
            ys.append(np.interp(grid, d['steps'], y, left=np.nan, right=np.nan))
    if not ys:
        return None
    ys = np.array(ys)
    return np.nanmean(ys, 0), np.nanmin(ys, 0), np.nanmax(ys, 0), len(ys)


def eval_points(curves, col):
    """verify.py evaluations: the raw values at each evaluated step, mean / min / max over seeds."""
    pts = [df[['steps', c]].dropna().rename(columns={c: 'y'}) for df in curves
           for c in [_first_col(df, col)] if c is not None]
    pts = [p for p in pts if len(p)]
    if not pts:
        return None
    g = pd.concat(pts).groupby('steps')['y']
    return g.mean(), g.min(), g.max(), len(pts)


class Figures:
    """Writes each figure to its own file, with the same colour per method in every figure."""

    def __init__(self, out, groups, ref, ref_label):
        self.out, self.groups, self.ref, self.ref_label, self.saved = out, groups, ref, ref_label, []
        cyc = plt.rcParams['axes.prop_cycle'].by_key()['color']
        self.color = {lab: cyc[i % len(cyc)] for i, lab in enumerate(groups)}
        self.switch = [df.loc[df['part'] == 'partB', 'steps'].min() for runs in groups.values()
                       for _, df, _ in runs if df is not None and (df['part'] == 'partB').any()
                       and (df['part'] == 'partA').any() and df['steps'].max() < 6e6]

    def _curves(self, runs):
        return [r[1] for r in runs if r[1] is not None]

    def _grid(self, curves):
        return np.linspace(max(df['steps'].min() for df in curves), min(df['steps'].max() for df in curves), 300)

    def _part_line(self, ax):
        if self.switch:
            x = float(np.median(self.switch)) / 1e6
            ax.axvline(x, color='grey', ls='--', lw=1)
            tr = ax.get_xaxis_transform()
            ax.text(x, 0.97, 'Part A: worlds 1-2  ', transform=tr, ha='right', va='top', fontsize=8, color='grey')
            ax.text(x, 0.97, '  Part B: all 32 stages', transform=tr, ha='left', va='top', fontsize=8, color='grey')

    def _ref(self, ax, i, what):
        if self.ref and i is not None and pd.notna(self.ref[i]):
            ax.axhline(self.ref[i], color='k', ls=':', lw=1.2, label=f'{self.ref_label}: {self.ref[i]} {what}'.strip())

    def _finish(self, fig, ax, name, title, ylabel, xlabel='training steps (millions)'):
        ax.set_title(title, fontsize=11)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc='best')
        fig.tight_layout()
        fig.savefig(os.path.join(self.out, name), dpi=150)
        plt.close(fig)
        self.saved.append(name)

    # ---- one training curve per method, min-max band over seeds
    def _draw_curve(self, ax, col, smooth):
        drawn = False
        for label, runs in self.groups.items():
            curves = self._curves(runs)
            b = band(curves, col, self._grid(curves), smooth)
            if b is None:
                continue
            mean, lo, hi, n = b
            grid = self._grid(curves)
            ax.plot(grid / 1e6, mean, color=self.color[label], label=f'{label} (n={n})')
            if n > 1:
                ax.fill_between(grid / 1e6, lo, hi, alpha=0.2, color=self.color[label])
            drawn = True
        self._part_line(ax)
        return drawn

    # ---- verify.py evaluations during training: raw points, min-max band over seeds
    def _draw_eval(self, ax, col):
        drawn = False
        for label, runs in self.groups.items():
            e = eval_points(self._curves(runs), col)
            if e is None:
                continue
            mean, lo, hi, n = e
            x = mean.index.values / 1e6
            ax.plot(x, mean.values, 'o-', ms=3.5, color=self.color[label], label=f'{label} (n={n})')
            if n > 1:
                ax.fill_between(x, lo.values, hi.values, alpha=0.2, color=self.color[label])
            drawn = True
        self._part_line(ax)
        return drawn

    def curve(self, name, col, title, ylabel, smooth=5, ref_i=None, what=''):
        fig, ax = plt.subplots(figsize=(8.5, 5))
        if not self._draw_curve(ax, col, smooth):
            plt.close(fig)
            return
        self._ref(ax, ref_i, what)
        self._finish(fig, ax, name, title + '\n(mean over seeds, band = min-max across seeds)', ylabel)

    def evals(self, name, col, title, ylabel, ref_i=None, what=''):
        fig, ax = plt.subplots(figsize=(8.5, 5))
        if not self._draw_eval(ax, col):
            plt.close(fig)
            return
        self._ref(ax, ref_i, what)
        self._finish(fig, ax, name, title + '\n(points = evaluations; mean over seeds, band = min-max)', ylabel)

    def overview(self, name, left, right, ev_txt):
        """The two-panel figure: training stages per episode and verify.py stages during training."""
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
        self._draw_curve(axes[0], left[0], 5)
        self._draw_eval(axes[1], 'eval_stages')
        self._ref(axes[1], 0, 'stages')
        axes[0].set_title(left[1], fontsize=11)
        axes[1].set_title(f'verify.py stages cleared during training (every {ev_txt} steps)', fontsize=11)
        for ax in axes:
            ax.set_xlabel('training steps (millions)')
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8, loc='upper left')
        fig.suptitle('Mean over seeds (line) and min-max across seeds (band)', fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(self.out, name), dpi=150)
        plt.close(fig)
        self.saved.append(name)

    def return_std(self, name):
        """Groupmate's figure: mean return of the last 20 episodes, +-1 std over seeds."""
        fig, ax = plt.subplots(figsize=(8.5, 5))
        drawn = False
        for label, runs in self.groups.items():
            curves = self._curves(runs)
            grid = self._grid(curves)
            ys = []
            for df in curves:
                c = _first_col(df, ('ep_return20', 'ep_return'))
                if c is None:
                    continue
                d = df[['steps', c]].dropna()
                if len(d) > 1:
                    ys.append(np.interp(grid, d['steps'], d[c], left=np.nan, right=np.nan))
            if not ys:
                continue
            ys = np.array(ys)
            mean, std = np.nanmean(ys, 0), np.nanstd(ys, 0)
            ax.plot(grid / 1e6, mean, lw=2, color=self.color[label], label=f'{label} (mean of {len(ys)} seeds)')
            ax.fill_between(grid / 1e6, mean - std, mean + std, alpha=0.15, color=self.color[label])
            drawn = True
        if not drawn:
            plt.close(fig)
            return
        self._part_line(ax)
        ax.spines[['top', 'right']].set_visible(False)
        self._finish(fig, ax, name, 'Score during training (shaded: +- 1 std over seeds)',
                     'Score (mean return, last 20 episodes)', 'Environment steps (millions)')

    def bars(self, name, per_seed, col, title, ylabel, ref_i=None):
        """Best checkpoint, one bar per method (mean over seeds), dots = seeds, error bar = std."""
        if col not in per_seed or per_seed[col].notna().sum() == 0:
            return
        fig, ax = plt.subplots(figsize=(max(6, 1.6 * per_seed['method'].nunique() + 2), 4.8))
        methods = [m for m in self.groups if m in set(per_seed['method'])]
        for i, m in enumerate(methods):
            v = per_seed.loc[per_seed['method'] == m, col].dropna()
            if not len(v):
                continue
            ax.bar(i, v.mean(), yerr=v.std() if len(v) > 1 else 0, capsize=4, color=self.color[m], alpha=0.8)
            ax.scatter([i] * len(v), v, color='k', s=14, zorder=3)
            ax.text(i, v.mean(), f' {v.mean():.4g}', ha='center', va='bottom', fontsize=8)
        if self.ref and ref_i is not None and pd.notna(self.ref[ref_i]):
            ax.axhline(self.ref[ref_i], color='k', ls=':', lw=1.2, label=f'{self.ref_label}: {self.ref[ref_i]}')
            ax.legend(fontsize=8)
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels(methods, rotation=15, ha='right', fontsize=8)
        ax.set_title(title, fontsize=11)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3, axis='y')
        fig.tight_layout()
        fig.savefig(os.path.join(self.out, name), dpi=150)
        plt.close(fig)
        self.saved.append(name)

    def critic_loss(self, name):
        """PPO fits the critic every rollout (v_loss); the DCPG family only in its aux phases (aux_v_loss)."""
        fig, ax = plt.subplots(figsize=(8.5, 5))
        drawn = False
        for label, runs in self.groups.items():
            curves = self._curves(runs)
            for col, ls, smooth, tag in (('v_loss', '-', 5, 'every rollout'), ('aux_v_loss', '-', 1, 'aux phases')):
                if not any(col in df and df[col].notna().any() for df in curves):
                    continue
                if col == 'aux_v_loss':
                    e = eval_points(curves, col)
                    mean, lo, hi, n = e
                    ax.plot(mean.index / 1e6, mean.values, 'o-', ms=3, color=self.color[label],
                            label=f'{label} ({tag})')
                else:
                    b = band(curves, col, self._grid(curves), smooth)
                    grid = self._grid(curves)
                    ax.plot(grid / 1e6, b[0], ls=ls, color=self.color[label], label=f'{label} ({tag})')
                drawn = True
        if not drawn:
            plt.close(fig)
            return
        ax.set_yscale('log')
        self._part_line(ax)
        self._finish(fig, ax, name, 'Critic error: 1/2 (V - return)^2 on normalised rewards\n'
                     'PPO trains the critic every rollout; DCPG / DDCPG only in the delayed aux phase', 'value loss (log scale)')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--runs', nargs='+', default=['runs_nature'], help='folders with the 3-seed runs')
    p.add_argument('--extra', nargs='*', default=['runs'],
                   help='folders with other runs to show separately (e.g. the 20M IMPALA PPO)')
    p.add_argument('--out', default='results')
    p.add_argument('--include-running', action='store_true',
                   help='also plot runs that have not finished yet, up to their current step (best.pt so far)')
    p.add_argument('--reference', default='pretrained.pt',
                   help="course baseline checkpoint run through verify.py ('' = none)")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    global INCLUDE_RUNNING
    INCLUDE_RUNNING = args.include_running

    groups = {}
    for i, r in enumerate(args.runs):
        if os.path.isdir(r):
            suffix = '' if i == 0 else f' ({os.path.basename(os.path.normpath(r))})'
            groups.update(discover(r, suffix))
    for r in args.extra:
        if os.path.isdir(r):
            for k, v in discover(r, ' [paper CNN, long run]').items():
                groups[k] = v
    if not groups:
        raise SystemExit('no runs found')
    global PLAY_ON
    PLAY_ON = any(run_is_play_on(d) for r in args.runs for d in glob.glob(os.path.join(r, '**', '*_s*'), recursive=True))
    ref = verify_reference(args.reference) if args.reference and os.path.exists(args.reference) else None
    ref_label = f'DDQN baseline ({os.path.basename(args.reference)}, 1M steps)'
    if ref:
        ref = ref + (replay_distance(args.reference),)
        print(f'{ref_label}: verify.py -> {ref[0]} stages, score {ref[1]}, distance {ref[2]}')

    # ------------------------------------------------------------ per-seed results
    rows = []
    for label, runs in groups.items():
        for seed, df, best in runs:
            if df is None:
                continue
            tail = df.tail(max(1, len(df) // 10))
            rcol = 'ep_return20' if 'ep_return20' in df and df['ep_return20'].notna().any() else 'ep_return'
            ood = df['dyn_ood_actions'].dropna() if 'dyn_ood_actions' in df else pd.Series(dtype=float)
            rows.append(dict(method=label, seed=seed, steps=int(df['steps'].max()),
                             verify_stages=best[0] if best else np.nan,
                             verify_score=best[1] if best else np.nan,
                             verify_max_x=best[2] if best else np.nan,
                             verify_distance=best[3] if best else np.nan,
                             final_train_dist=(tail['ep_dist'].mean() if 'ep_dist' in tail and tail['ep_dist'].notna().any()
                                               else tail['ep_x'].mean()),
                             final_train_x=tail['ep_x'].mean(), final_flag_rate=tail['ep_clear'].mean(),
                             final_return=tail[rcol].mean() if rcol in tail else np.nan,
                             ood_actions=ood.tail(3).mean() if len(ood) else np.nan,
                             minutes=df.attrs.get('minutes', np.nan),
                             steps_per_s=df['fps'].dropna().iloc[-1] if 'fps' in df and df['fps'].notna().any() else np.nan))
    per_seed = pd.DataFrame(rows).sort_values(['method', 'seed'])
    per_seed.to_csv(os.path.join(args.out, 'results_per_seed.csv'), index=False)
    agg = per_seed.groupby('method').agg(
        seeds=('seed', 'count'), steps=('steps', 'max'),
        stages_mean=('verify_stages', 'mean'), stages_std=('verify_stages', 'std'),
        stages_best=('verify_stages', 'max'),
        score_mean=('verify_score', 'mean'), score_std=('verify_score', 'std'),
        score_best=('verify_score', 'max'),
        dist_mean=('verify_distance', 'mean'), dist_std=('verify_distance', 'std'),
        train_dist_mean=('final_train_dist', 'mean'), train_dist_std=('final_train_dist', 'std'),
        train_x_mean=('final_train_x', 'mean'), train_x_std=('final_train_x', 'std'),
        flag_rate_mean=('final_flag_rate', 'mean'), ood_actions=('ood_actions', 'mean'),
        return_mean=('final_return', 'mean'), return_std=('final_return', 'std'),
        minutes=('minutes', 'mean'), steps_per_s=('steps_per_s', 'mean'),
    ).reset_index().sort_values(['stages_mean', 'score_mean', 'return_mean' if PLAY_ON else 'train_x_mean'],
                                ascending=False)
    agg.to_csv(os.path.join(args.out, 'results_table.csv'), index=False)

    # ------------------------------------------------------------ figures, one file each
    F = Figures(args.out, groups, ref, ref_label)
    ev = sorted({int(json.load(open(f)).get('eval_every', 500_000)) for r in args.runs
                 for f in glob.glob(os.path.join(r, '**', 'config.json'), recursive=True)} or {500_000})
    ev_txt = ' / '.join(f'{e // 1000}k' for e in ev)
    clear_title = ('Training: stages cleared per episode (from 1-1, 3 lives)' if PLAY_ON
                   else 'Training: fraction of episodes reaching the flag')
    clear_y = 'stages cleared per episode' if PLAY_ON else 'fraction of episodes'
    dist_title = ('Training: distance per episode (x, summed over stages)' if PLAY_ON
                  else 'Training: furthest distance per episode (x position)')

    F.overview('00_overview_stages.png', ('ep_clear', clear_title), 'eval_stages', ev_txt)
    F.curve('01_train_stages_per_episode.png', 'ep_clear', clear_title, clear_y)
    F.curve('02_train_distance_per_episode.png', ('ep_dist', 'ep_x'), dist_title, 'distance (x)')
    F.curve('03_train_game_score_per_episode.png', 'ep_score', 'Training: in-game score per episode', 'game score')
    F.return_std('04_train_return_last20.png')
    F.evals('05_verify_stages_during_training.png', 'eval_stages',
            f'verify.py game during training (every {ev_txt} steps): stages cleared', 'stages cleared', 0, 'stages')
    F.evals('06_verify_score_during_training.png', 'eval_score',
            f'verify.py game during training (every {ev_txt} steps): game score', 'game score', 1)
    F.evals('07_verify_distance_during_training.png', 'eval_dist',
            f'verify.py game during training (every {ev_txt} steps): distance', 'distance (x)', 2)
    F.bars('08_best_verify_stages.png', per_seed, 'verify_stages', 'verify.py: stages cleared (best checkpoint)',
           'stages cleared', 0)
    F.bars('09_best_verify_score.png', per_seed, 'verify_score', 'verify.py: game score (best checkpoint)',
           'game score', 1)
    F.bars('10_best_verify_distance.png', per_seed, 'verify_distance', 'verify.py: distance (best checkpoint)',
           'distance (x)', 2)
    F.evals('11_disc_wrong_actions_accepted.png', 'dyn_ood_actions',
            'Forward discriminator: wrong actions accepted as real (of 7; paper Table 10)\nlower = it uses the action',
            'wrong actions accepted')
    F.evals('12_disc_acc_real.png', 'dyn_pos_acc', 'Discriminator accuracy on real transitions (s, a, s\')',
            'accuracy')
    F.evals('13_disc_acc_wrong_next_state.png', 'dyn_fwd_neg_acc',
            'Discriminator accuracy on forward negatives (wrong next screen)', 'accuracy')
    F.evals('14_disc_acc_wrong_action.png', 'dyn_inv_neg_acc',
            'Discriminator accuracy on inverse negatives (wrong action)', 'accuracy')
    F.critic_loss('15_critic_value_loss.png')
    F.curve('16_policy_entropy.png', 'entropy', 'Policy entropy (exploration)', 'entropy (nats)')
    F.bars('17_training_time.png', per_seed, 'minutes', 'Training time per run (wall clock)', 'minutes')

    # ------------------------------------------------------------ verdict
    def fmt(m, s):
        return f'{m:.2f} ± {0 if pd.isna(s) else s:.2f}'
    train_col = 'final training return, last 20 episodes (mean ± std)' if PLAY_ON \
        else 'final training x (mean ± std)'
    clear_col = 'stages per training episode' if PLAY_ON else 'flag rate'
    lines = ['# Results summary', '',
             ('Training mode: every episode starts at 1-1 and plays on until game over (like verify.py).'
              if PLAY_ON else 'Training mode: one stage per episode, random stage.'), '',
             '| method | seeds | steps | verify.py stages (mean ± std) | best | verify.py score (mean ± std) | '
             f'verify.py distance (mean ± std) | training distance per episode | {clear_col} | {train_col} | '
             'wrong actions accepted by forward disc. | minutes per run |',
             '|---|---|---|---|---|---|---|---|---|---|---|---|']
    if ref:
        lines.append(f'| {ref_label} | 1 | 1.0M | {ref[0]} | {ref[0]} | {ref[1]} | {ref[2]} | | | | | |')
    for _, r in agg.iterrows():
        tr = fmt(r['return_mean'], r['return_std']) if PLAY_ON else fmt(r['train_x_mean'], r['train_x_std'])
        lines.append(f"| {r['method']} | {r['seeds']} | {r['steps'] / 1e6:.1f}M | {fmt(r['stages_mean'], r['stages_std'])} | "
                     f"{r['stages_best']:.0f} | {fmt(r['score_mean'], r['score_std'])} | "
                     f"{fmt(r['dist_mean'], r['dist_std'])} | {fmt(r['train_dist_mean'], r['train_dist_std'])} | "
                     f"{r['flag_rate_mean']:.2f} | {tr} | "
                     + (('%.2f' % r['ood_actions']) if pd.notna(r['ood_actions']) else '') + ' | '
                     + (('%.0f' % r['minutes']) if pd.notna(r['minutes']) else '') + ' |')
    comparable = agg[~agg['method'].str.contains(r'\[')]
    lines += ['', '## Verdict (comparable runs only: same network, same steps)', '']
    if len(comparable) >= 2:
        a, b = comparable.iloc[0], comparable.iloc[1]
        gap_stages = a['stages_mean'] - b['stages_mean']
        tm, ts = ('return_mean', 'return_std') if PLAY_ON else ('train_x_mean', 'train_x_std')
        gap_x = a[tm] - b[tm]
        spread = np.nanmax([a[ts], b[ts], 1e-9])
        clear = gap_stages > 0 and (a['stages_mean'] - (a['stages_std'] or 0)) > (b['stages_mean'] + (b['stages_std'] or 0))
        lines.append(f"Ranked first: **{a['method']}** (verify.py stages {a['stages_mean']:.2f} vs "
                     f"{b['stages_mean']:.2f}; score {a['score_mean']:.0f} vs {b['score_mean']:.0f}; "
                     f"{'training return' if PLAY_ON else 'training x'} {a[tm]:.0f} vs {b[tm]:.0f}), "
                     f"second: {b['method']}.")
        if clear:
            lines.append('The gap is larger than the seed-to-seed spread, so it is a clear difference.')
        elif abs(gap_x) < spread:
            lines.append('The difference is within the seed-to-seed spread: with this many seeds the methods '
                         'are not clearly different.')
        else:
            lines.append('The difference is suggestive but overlaps with the seed-to-seed spread; '
                         'more seeds would be needed to be sure.')
    if ref:
        lines += ['', f'## Against the DDQN baseline ({os.path.basename(args.reference)}, the professor\'s DDQN: '
                      f'{ref[0]} stages, score {ref[1]})', '']
        for meth, g in per_seed.groupby('method'):
            n = len(g)
            more = int((g['verify_stages'] > ref[0]).sum())
            tie_better = int(((g['verify_stages'] == ref[0]) & (g['verify_score'] > ref[1])).sum())
            lines.append(f'- {meth}: {more}/{n} seeds clear more stages; {tie_better}/{n} clear the same number '
                         f'with a higher score; best seed {g["verify_stages"].max():.0f} stages, '
                         f'score {g["verify_score"].max():.0f}.')
    best_overall = per_seed.sort_values(['verify_stages', 'verify_score', 'verify_max_x'], ascending=False).iloc[0]
    lines += ['', f"Best single checkpoint (submit this): **{best_overall['method']}, seed {best_overall['seed']}** "
                  f"- {best_overall['verify_stages']:.0f} stages, score {best_overall['verify_score']:.0f}."]
    open(os.path.join(args.out, 'results_table.md'), 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print(f'\nSaved in {args.out}/: ' + ', '.join(F.saved) + ', results_table.md, results_table.csv, results_per_seed.csv')


if __name__ == '__main__':
    main()
