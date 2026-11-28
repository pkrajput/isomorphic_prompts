"""Generate the three-model dynamic opcode entropy and JSD figures.

Reads saved execution-trace summaries from evidence/dynamic_opcode_full/
(entropy_plot_records.csv and jsd_plot_records.csv) and exports monochrome
vector PDFs, PNG previews, and Table 5 summary metrics.
"""
from pathlib import Path
import hashlib
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'evidence/dynamic_opcode_full'
OUT = ROOT / 'figures_dynamic_final'

MODELS = ['codestral-22b', 'gemini-2.0-flash', 'gemini-2.5-flash']
NAMES = ['Codestral-22B', 'Gemini-2.0-Flash', 'Gemini-2.5-Flash']
DATASETS = ['bigobench', 'effibench', 'mbpp']
DS_NAMES = {'bigobench': 'BigOBench', 'effibench': 'EffiBench', 'mbpp': 'MBPP'}
CONDITIONS = ['Original', 'Syn-20%', 'Syn-40%', 'ISO']
STYLES = {
    'Original': ('0.0', '-'),
    'ISO': ('0.20', '--'),
    'Syn-20%': ('0.35', ':'),
    'Syn-40%': ('0.50', '-.'),
}
BOX_COLORS = {'ISO': '#c7c7c7', 'Syn-20%': '#aeaeae', 'Syn-40%': '#999999'}


def architecture_groups(fig, axes):
    for label, first, last in [('Dense', 0, 0), ('Sparse MoE', 1, 2)]:
        x = (axes[0, first].get_position().x0 + axes[0, last].get_position().x1) / 2
        fig.text(x, 0.992, label, ha='center', va='top', fontsize=7.5, fontweight='bold')
    x = (axes[0, 0].get_position().x1 + axes[0, 1].get_position().x0) / 2
    fig.add_artist(plt.Line2D(
        [x, x],
        [axes[-1, 0].get_position().y0, axes[0, 0].get_position().y1],
        transform=fig.transFigure, color='0.65', linewidth=0.6, linestyle=':',
    ))


def entropy_figure(entropy):
    fig, axes = plt.subplots(6, 3, figsize=(5.14, 7.10), squeeze=False)
    fig.subplots_adjust(left=0.115, right=0.99, top=0.925, bottom=0.09, hspace=0.48, wspace=0.18)
    handles = None
    for di, ds in enumerate(DATASETS):
        vals = entropy.loc[entropy.Dataset == ds, 'Entropy']
        pad = max(0.15, 0.08 * (vals.max() - vals.min()))
        limits = (max(0, vals.min() - pad), vals.max() + pad)
        grid = np.linspace(*limits, 600)
        for si, status in enumerate(['Pass', 'All']):
            row = si * len(DATASETS) + di
            peak = 0.0
            for col, model in enumerate(MODELS):
                ax = axes[row, col]
                data = entropy[(entropy.Dataset == ds) & (entropy.Model == model)]
                if status == 'Pass':
                    data = data[data.Status == 'Pass']
                for condition in CONDITIONS:
                    samples = data.loc[data.Condition == condition, 'Entropy'].to_numpy()
                    color, line = STYLES[condition]
                    if len(samples) > 1 and np.std(samples) > 1e-10:
                        density = gaussian_kde(samples, bw_method='scott')(grid)
                        peak = max(peak, float(density.max()))
                        ax.plot(grid, density, color=color, ls=line, lw=0.9, label=condition)
                    elif len(samples):
                        ax.axvline(samples[0], color=color, ls=line, lw=0.9, label=condition)
                if row == 0:
                    ax.set_title(NAMES[col], fontsize=7.0, fontweight='bold', pad=7)
                ax.set_xlim(limits)
                ax.xaxis.set_major_locator(MaxNLocator(4, integer=True))
                ax.yaxis.set_major_locator(MaxNLocator(2))
                ax.tick_params(length=2, width=0.5, pad=2)
                if col:
                    ax.tick_params(labelleft=False)
                if handles is None:
                    handles = ax.get_legend_handles_labels()
            for ax in axes[row]:
                ax.set_ylim(0, max(0.1, peak * 1.06))
            box = axes[row, 0].get_position()
            fig.text(
                0.015, (box.y0 + box.y1) / 2,
                DS_NAMES[ds] + ' · ' + ('Working' if status == 'Pass' else 'Combined'),
                rotation=90, ha='center', va='center', fontsize=6.5,
            )
    fig.text(0.55, 0.052, 'Shannon entropy (bits)', ha='center', fontsize=7.5)
    fig.legend(
        *handles, loc='lower center', bbox_to_anchor=(0.55, 0.004), ncol=4,
        frameon=False, fontsize=7.0, handlelength=2.5, columnspacing=1.5,
    )
    y = (axes[2, 0].get_position().y0 + axes[3, 0].get_position().y1) / 2
    fig.add_artist(plt.Line2D(
        [0.075, 0.99], [y, y], transform=fig.transFigure,
        color='0.65', linewidth=0.6, linestyle=':',
    ))
    architecture_groups(fig, axes)
    return fig


def jsd_figure(jsd):
    fig, axes = plt.subplots(3, 3, figsize=(5.14, 5.55), squeeze=False)
    fig.subplots_adjust(left=0.115, right=0.99, top=0.90, bottom=0.11, hspace=0.68, wspace=0.18)
    for row, ds in enumerate(DATASETS):
        for col, model in enumerate(MODELS):
            ax = axes[row, col]
            for pos, condition in enumerate(CONDITIONS[1:], 1):
                vals = jsd.loc[
                    (jsd.Dataset == ds) & (jsd.Model == model) & (jsd.Condition == condition),
                    'JSD',
                ]
                if len(vals):
                    ax.boxplot(
                        [vals], positions=[pos], widths=0.52, patch_artist=True,
                        whis=1.5, showfliers=True,
                        boxprops=dict(facecolor=BOX_COLORS[condition], edgecolor='0.2', linewidth=0.65),
                        medianprops=dict(color='black', linewidth=0.85),
                        whiskerprops=dict(color='0.2', linewidth=0.65),
                        capprops=dict(color='0.2', linewidth=0.65),
                        flierprops=dict(marker='.', markersize=2.0, markeredgewidth=0, markerfacecolor='0.35', alpha=0.45),
                    )
                else:
                    ax.text(pos, 0.45, 'No\npair', ha='center', va='center', fontsize=6.5)
            ax.set(xlim=(0.35, 3.65), ylim=(-0.035, 1.02), yticks=np.arange(0, 1.01, 0.2))
            ax.set_xticks([1, 2, 3], ['Syn-20', 'Syn-40', 'ISO'])
            ax.tick_params(length=2, width=0.5, pad=2)
            if row == 0:
                ax.set_title(NAMES[col], fontsize=7.0, fontweight='bold', pad=7)
            if col:
                ax.tick_params(labelleft=False)
            else:
                ax.set_ylabel('JSD', fontsize=7.5)
        bounds = axes[row, 1].get_position()
        fig.text(0.55, bounds.y0 - 0.082, f'({chr(97 + row)}) {DS_NAMES[ds]}', ha='center', fontsize=8.0)
    architecture_groups(fig, axes)
    return fig


def main():
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 7.0, 'axes.linewidth': 0.65,
        'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'pdf.fonttype': 42, 'ps.fonttype': 42,
    })
    OUT.mkdir(parents=True, exist_ok=True)
    entropy = pd.read_csv(SRC / 'entropy_plot_records.csv')
    jsd = pd.read_csv(SRC / 'jsd_plot_records.csv')
    entropy = entropy[entropy.Model.isin(MODELS)].copy()
    jsd = jsd[jsd.Model.isin(MODELS)].copy()

    summary = jsd.groupby(['Model', 'Dataset', 'Condition']).JSD.agg(
        N='size',
        Median='median',
        P90=lambda x: x.quantile(0.9),
        NearZeroPercent=lambda x: 100 * (x <= 0.01).mean(),
    ).reset_index()
    summary.to_csv(OUT / 'jsd_summary.csv', index=False)
    summary[summary.Condition == 'ISO'].to_csv(OUT / 'table5_dynamic_summary.csv', index=False)

    figs = [entropy_figure(entropy), jsd_figure(jsd)]
    for fig, stem in zip(figs, ['Figure_5_three_models', 'Figure_6_three_models']):
        fig.savefig(OUT / (stem + '.pdf'), facecolor='white')
        fig.savefig(OUT / (stem + '.png'), dpi=300, facecolor='white')
    with PdfPages(OUT / 'Figures_5_and_6_three_models.pdf') as pdf:
        for fig in figs:
            pdf.savefig(fig)
    plt.close('all')

    method = {
        'models': MODELS,
        'condition_order': CONDITIONS,
        'architecture_groups': {'Dense': MODELS[:1], 'Sparse MoE': MODELS[1:]},
        'entropy_row_order': [f'{status}: {ds}' for status in ['Working', 'Combined'] for ds in DATASETS],
        'cohort': 'Validated cohorts (621 BigOBench, 322 EffiBench, 241 MBPP).',
        'source_files': {
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [SRC / 'entropy_plot_records.csv', SRC / 'jsd_plot_records.csv']
        },
    }
    (OUT / 'method.json').write_text(json.dumps(method, indent=2) + '\n')
    print(OUT / 'Figure_5_three_models.pdf', OUT / 'Figure_6_three_models.pdf')


if __name__ == '__main__':
    main()
