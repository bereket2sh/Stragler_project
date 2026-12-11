"""Make the report figures and tables from synth_out/results_main.csv and results_sampling.csv.

Usage (from repo root):  python synth/make_figures.py
Output: synth_out/figures/*.png and synth_out/figures/tables.md
"""
import os

import matplotlib
matplotlib.use('Agg')
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'synth_out')
FIG = os.path.join(OUT, 'figures')
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = '#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac'
TEXT, TEXT2, GRID = '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({
    'font.family': 'DejaVu Serif', 'font.size': 9, 'axes.edgecolor': TEXT2, 'axes.labelcolor': TEXT,
    'xtick.color': TEXT2, 'ytick.color': TEXT2, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'lines.linewidth': 2,
    'legend.frameon': False, 'savefig.dpi': 300, 'savefig.bbox': 'tight',
})


def agg(df, by, col):
    g = df.groupby(by, sort=False)[col]
    return g.mean(), g.min(), g.max()


def errline(ax, x, df, col, color, marker, ls, label):
    m, lo, hi = agg(df, 'x', col)
    ax.errorbar(m.index, m.values, yerr=[m.values - lo.values, hi.values - m.values], color=color, marker=marker,
                ms=6, ls=ls, capsize=2, elinewidth=1, label=label, mec='white', mew=0.8)


def fig_magnitude(d, ax=None):
    """Error vs slowdown factor for one slow GPU and one slow stage, mean vs median ideal."""
    own = ax is None
    w = d[d.group == 'worker_mag'].copy()
    w['x'] = w.config.str.extract(r'f([\d.]+)')[0].astype(float)
    s = d[(d.group == 'stage_mag') & d.config.str.startswith('stage3')].copy()
    s['x'] = s.config.str.extract(r'f([\d.]+)')[0].astype(float)
    if own:
        fig, ax = plt.subplots(figsize=(6.2, 3.0))
    errline(ax, None, w, 'err_pct_mean', BLUE, 'o', '-', 'One slow GPU, mean ideal (released)')
    errline(ax, None, s, 'err_pct_mean', ORANGE, 's', '-', 'Slow last stage, mean ideal (released)')
    errline(ax, None, w, 'err_pct_median', BLUE, 'o', '--', 'One slow GPU, median ideal')
    errline(ax, None, s, 'err_pct_median', ORANGE, 's', '--', 'Slow last stage, median ideal')
    ax.axhline(0, color=TEXT2, lw=0.8)
    ax.set_xlabel('Slowdown factor k of the straggling compute operations')
    ax.set_ylabel('Error of estimated S (%)')
    ax.set_xticks([1.1, 1.5, 2.0, 3.0], ['1.1', '1.5', '2', '3'])
    if own:
        ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=7.5)
    else:
        h, _ = ax.get_legend_handles_labels()
        ax.legend(h, ['1 GPU, mean', 'Stage, mean', '1 GPU, median',
                      'Stage, median'], loc='lower right', fontsize=6.5)
        ax.set_xlabel('Slowdown factor k')
    if own:
        fig.savefig(f'{FIG}/fig_magnitude.png')
        plt.close(fig)


def fig_multi(d, ax=None):
    """Error vs number of slow GPUs, mean vs median ideal (grouped bars, seed range as whiskers)."""
    own = ax is None
    m = d[d.group == 'multi'].copy()
    m['x'] = m.config.str.extract(r'k(\d+)')[0].astype(int)
    if own:
        fig, ax = plt.subplots(figsize=(4.2, 2.8))
    xs = np.arange(4)
    for i, (col, color, lab) in enumerate([('err_pct_mean', BLUE, 'Mean ideal (released)'),
                                           ('err_pct_median', ORANGE, 'Median ideal')]):
        mu, lo, hi = agg(m, 'x', col)
        ax.bar(xs + (i - 0.5) * 0.38, mu.values, 0.36, color=color, label=lab,
               yerr=[mu.values - lo.values, hi.values - mu.values], ecolor=TEXT2, capsize=2, edgecolor='white', lw=1)
    ax.axhline(0, color=TEXT2, lw=0.8)
    ax.set_xticks(xs, [f'{k}' for k in mu.index])
    ax.set_xlabel('Number of GPUs slowed 1.5x (of 16)')
    ax.set_ylabel('Error of estimated S (%)')
    ax.grid(axis='x', visible=False)
    ax.legend(loc='lower left', fontsize=7.5)
    if own:
        fig.savefig(f'{FIG}/fig_multi.png')
        plt.close(fig)


def fig_bias_model(d, ax=None):
    """Measured error (mean ideal) vs error predicted from the inflation of the mean compute duration."""
    groups = [('worker_mag', 'One slow GPU', BLUE, 'o'), ('worker_loc', 'One slow GPU (other spot)', BLUE, 'D'),
              ('multi', 'Several slow GPUs', AQUA, '^'), ('stage_mag', 'Slow stage', ORANGE, 's'),
              ('seqlen', 'Long sequences', MAGENTA, 'v'), ('template', 'ST / SE templates', YELLOW, 'P')]
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(4.4, 3.6))
    lim = [min(d.pred_err_pct.min(), d.err_pct_mean.min()) - 1.5, 1.5]
    ax.plot(lim, lim, color=TEXT2, lw=1, ls=':', zorder=0)
    if own:
        ax.text(lim[0] + 1, lim[0] + 3.2, 'measured = predicted', color=TEXT2, fontsize=7, rotation=38)
    for g, lab, c, mk in groups:
        x = d[d.group == g]
        ax.scatter(x.pred_err_pct, x.err_pct_mean, s=34, color=c, marker=mk, label=lab, edgecolor='white', lw=0.8)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel('Predicted error: 1 / (mean compute inflation) - 1 (%)')
    ax.set_ylabel('Measured error, mean ideal (%)')
    ax.legend(loc='lower right', fontsize=7 if own else 6.5)
    if not own:
        ax.set_xlabel('Predicted error, 1/m - 1 (%)')
    if own:
        fig.savefig(f'{FIG}/fig_bias_model.png')
        plt.close(fig)


def fig_sampling(ds, ax=None):
    """Error vs number of profiled steps for a straggler active in 10%, 25%, 100% of steps."""
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(6.2, 3.0))
    for frac, c, mk, lab in [(0.1, BLUE, 'o', 'Active in 10% of steps'), (0.25, ORANGE, 's', 'Active in 25% of steps'),
                             (1.0, AQUA, '^', 'Active in every step')]:
        x = ds[ds.step_frac == frac]
        g = x.groupby('n_steps')['err_vs_full_pct']
        mu, lo, hi = g.mean(), g.min(), g.max()
        off = {0.1: -0.04, 0.25: 0.0, 1.0: 0.04}[frac]
        xs = mu.index.to_numpy() * (1 + off)
        ax.errorbar(xs, mu.values, yerr=[mu.values - lo.values, hi.values - mu.values], color=c, marker=mk, ms=7,
                    ls='none', capsize=3, elinewidth=1.5, label=lab, mec='white', mew=0.8)
    ax.axhline(0, color=TEXT2, lw=0.8)
    ax.set_xscale('log')
    ax.set_xticks([2, 5, 10, 20, 44], ['2', '5', '10', '20', '44 (all)'])
    ax.minorticks_off()
    ax.set_xlabel('Number of profiled steps (random sample of 44)')
    ax.set_ylabel('Error vs. whole-run slowdown (%)')
    if not own:
        ax.set_ylim(-20, 45)
        ax.set_xlabel('Profiled steps (random sample of 44)')
    ax.legend(loc='upper right', fontsize=7.5 if own else 6.5,
              title='Marker = mean of 10 samples; bar = min to max', title_fontsize=7 if own else 6)
    if own:
        fig.savefig(f'{FIG}/fig_sampling.png')
        plt.close(fig)


def fig_pairs(d, ds):
    """The two side-by-side figures used in the 6-page report."""
    for name, draws in [('report_fig1.png', [lambda a: fig_magnitude(d, a), lambda a: fig_multi(d, a)]),
                        ('report_fig2.png', [lambda a: fig_bias_model(d, a), lambda a: fig_sampling(ds, a)])]:
        fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.1), gridspec_kw={'wspace': 0.32})
        for i, (ax, draw) in enumerate(zip(axes, draws)):
            draw(ax)
            ax.set_title(f'({"ab"[i]})', loc='left', fontsize=9, fontweight='bold')
        fig.savefig(f'{FIG}/{name}')
        plt.close(fig)


def tables(d, ds):
    lines = []
    s = d.groupby(['group', 'config'], sort=False).agg(
        true_S=('true_S', 'mean'), est_mean=('est_S_mean', 'mean'), err_mean=('err_pct_mean', 'mean'),
        err_mean_min=('err_pct_mean', 'min'), err_mean_max=('err_pct_mean', 'max'),
        pred=('pred_err_pct', 'mean'), est_median=('est_S_median', 'mean'), err_median=('err_pct_median', 'mean'),
        top_dp=('top_dp_ok_mean', 'mean'), top_stage=('top_stage_ok_mean', 'mean'),
        replay=('replay_mean', 'max'), M_W=('M_W', 'max'), M_S=('M_S', 'max'))
    lines.append('## Main results (mean over 3 seeds)\n')
    lines.append(s.round(4).to_markdown())
    lines.append('\n\n## Sampling (error vs whole run, %)\n')
    lines.append(ds.groupby(['step_frac', 'n_steps'])['err_vs_full_pct'].agg(['mean', 'std', 'min', 'max'])
                 .round(2).to_markdown())
    lines.append('\n\n## Sampling (error vs profiled steps only, %)\n')
    lines.append(ds.groupby(['step_frac', 'n_steps'])['err_vs_profiled_pct'].agg(['mean', 'std', 'min', 'max'])
                 .round(2).to_markdown())
    loc = d[d.group.isin(['worker_mag', 'worker_loc', 'multi', 'stage_mag', 'template'])]
    lines.append(f'\n\nLocalized traces: {len(loc)}; top DP rank correct (mean ideal): {int(loc.top_dp_ok_mean.sum())}; '
                 f'top stage correct: {int(loc.top_stage_ok_mean.sum())}; median ideal: '
                 f'{int(loc.top_dp_ok_median.sum())} / {int(loc.top_stage_ok_median.sum())}')
    comp = d[d.group.isin(['worker_mag', 'worker_loc', 'multi', 'stage_mag', 'seqlen', 'template', 'template_spread'])]
    gap = (comp.err_pct_mean - comp.pred_err_pct).abs()
    lines.append(f'\nBias model |measured - predicted| over {len(comp)} compute traces: max {gap.max():.2f} pp, '
                 f'mean {gap.mean():.2f} pp')
    lines.append(f'\nReplay check (launch_slowdown) range over all traces: {d.replay_mean.min():.6f} - '
                 f'{d.replay_mean.max():.6f}')
    open(f'{FIG}/tables.md', 'w').write('\n'.join(lines))


def main():
    os.makedirs(FIG, exist_ok=True)
    d = pd.read_csv(f'{OUT}/results_main.csv')
    ds = pd.read_csv(f'{OUT}/results_sampling.csv')
    fig_magnitude(d)
    fig_multi(d)
    fig_bias_model(d)
    fig_sampling(ds)
    fig_pairs(d, ds)
    tables(d, ds)
    print(open(f'{FIG}/tables.md').read())


if __name__ == '__main__':
    main()
