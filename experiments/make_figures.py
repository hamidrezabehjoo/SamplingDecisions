#!/usr/bin/env python
"""Rebuild all paper figures from figdata/*.csv produced by make_figure_data.sh.

Usage:  python experiments/make_figures.py            (expects ../figdata or ./figdata)
Writes: fig/fig_sweep_5x5.pdf, fig/fig_energy_5x5.pdf, fig/fig_ordering.pdf
        (+ .png copies) into the directory given by --out.
"""
import argparse, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'font.size': 8.5, 'axes.titlesize': 9, 'axes.labelsize': 8.5,
                     'legend.fontsize': 7.5, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
                     'axes.linewidth': 0.7, 'lines.linewidth': 1.4,
                     'font.family': 'DejaVu Sans'})

C = {'Uniform-Alg1': '#7f7f7f', 'MF-Alg1': '#1f77b4', 'BP-Alg1': '#d62728',
     'LBP-Alg1': '#ff7f0e', 'Exact-DF': '#000000', 'MCMC': '#9467bd'}
LBL = {'Uniform-Alg1': 'Uniform', 'MF-Alg1': 'Mean-field', 'BP-Alg1': 'Belief prop.',
       'LBP-Alg1': 'Local-Boltzmann', 'Exact-DF': 'Exact i.i.d.', 'MCMC': 'MCMC'}
MK = {'Uniform-Alg1': 'D', 'MF-Alg1': 'o', 'BP-Alg1': 's', 'LBP-Alg1': '^'}
MET = [('delta1', r'$\Delta_1$ (singletons)'), ('delta2', r'$\Delta_2$ (pairs)'),
       ('kl', r'$\mathcal{F}$ (free-energy proxy)'), ('npll', 'NPLL')]
ORDER = ['Uniform-Alg1', 'MF-Alg1', 'BP-Alg1', 'LBP-Alg1']

EN_ORD = [('Uniform IOM', 'Uniform'), ('Mean-field IOM', 'Mean-field'),
          ('Belief-propagation IOM', 'Belief prop.'), ('Local-Boltzmann prior', 'Local-Boltzmann')]
EN_C = {'Uniform IOM': '#7f7f7f', 'Mean-field IOM': '#1f77b4',
        'Belief-propagation IOM': '#d62728', 'Local-Boltzmann prior': '#ff7f0e'}


def save(fig, out, name):
    fig.savefig(os.path.join(out, name + '.pdf'), bbox_inches='tight')
    fig.savefig(os.path.join(out, name + '.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print('wrote', name)


def fig_sweep(sw, out):
    fig, axes = plt.subplots(1, 4, figsize=(13.2, 2.9), sharex=True)
    Ks = sorted(sw['K=S'].unique())
    for ax, (met, lab) in zip(axes, MET):
        for m in ORDER:
            d = sw[(sw.method == m) & (sw.metric == met)].set_index('K=S').loc[Ks]
            ax.errorbar(Ks, d['mean'], yerr=d['std'], marker=MK[m], ms=4, color=C[m],
                        label=LBL[m], capsize=2, elinewidth=0.8, markeredgewidth=0.8)
        ref = sw[(sw.method == 'Exact-DF') & (sw.metric == met)]['mean'].iloc[0]
        rsd = sw[(sw.method == 'Exact-DF') & (sw.metric == met)]['std'].iloc[0]
        ax.axhline(ref, color='k', ls='--', lw=1.0)
        ax.axhspan(ref - rsd, ref + rsd, color='k', alpha=0.12, lw=0)
        mc = sw[(sw.method == 'MCMC') & (sw.metric == met)]
        ax.axhline(mc['mean'].iloc[0], color=C['MCMC'], ls=':', lw=1.0)
        ax.set_xscale('log'); ax.set_xlabel(r'path budget $K=S$')
        ax.set_title(lab, pad=4); ax.grid(alpha=0.25, lw=0.4)
        ax.set_xticks(Ks); ax.set_xticklabels([f'{k//1000}k' for k in Ks])
    handles = [plt.Line2D([], [], color=C[m], marker=MK[m], ms=4, label=LBL[m]) for m in ORDER] + \
              [plt.Line2D([], [], color='k', ls='--', label='Exact i.i.d.'),
               plt.Line2D([], [], color=C['MCMC'], ls=':', label='MCMC')]
    fig.legend(handles=handles, loc='lower center', ncol=6, frameon=False,
               bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    save(fig, out, 'fig_sweep_5x5')


def fig_energy(en, out):
    xc = 0.5 * (en.bin_left + en.bin_right)
    fig, axes = plt.subplots(1, 4, figsize=(13.2, 2.7), sharex=True)
    for i, (col, lab) in enumerate(EN_ORD):
        ax = axes[i]
        ax.fill_between(xc, en.exact_pmf, step='mid', color='k', alpha=0.18, lw=0,
                        label='exact (enumeration)')
        ax.step(xc, en[col], where='mid', color=EN_C[col], lw=1.3, label=lab)
        ax.set_title(f'({chr(97+i)}) {lab}', pad=4)
        ax.grid(alpha=0.25, lw=0.4); ax.set_xlabel(r'energy $E(\sigma)$')
        ax.set_ylim(0, max(en[col].max(), en.exact_pmf.max()) * 1.15)
    axes[0].set_ylabel('probability mass per bin')
    axes[0].legend(loc='upper left', frameon=False)
    fig.tight_layout()
    save(fig, out, 'fig_energy_5x5')


def dose(ax, df, title, logy=False, tag='a', ann_from=4):
    ad = df[df.arm == 'adaptive']; fx = df[df.arm == 'fixed']
    betas = sorted(ad.beta.unique())
    means = [ad[ad.beta == b].ess_over_K.mean() for b in betas]
    stds = [ad[ad.beta == b].ess_over_K.std() for b in betas]
    xs = np.arange(len(betas))
    ax.axhline(fx.ess_over_K.mean(), color='k', ls='--', lw=1.1,
               label='fixed canonical order')
    ax.axhspan(fx.ess_over_K.mean() - fx.ess_over_K.std(),
               fx.ess_over_K.mean() + fx.ess_over_K.std(), color='k', alpha=0.12, lw=0)
    ax.errorbar(xs, means, yerr=stds, marker='o', ms=5, color='#2166ac', capsize=2.5,
                elinewidth=0.9, lw=1.4, zorder=3)
    for x, b, m in zip(xs, betas, means):
        if b < 0:
            ax.plot(x, m, 'o', color='#b2182b', ms=5, zorder=4)
    ess0 = ad[ad.beta == 0].ess_over_K.mean()
    k = 0
    for x, (b, m) in enumerate(zip(betas, means)):
        if b >= ann_from and m / ess0 >= 2:
            off = (0, 8) if k % 2 == 0 else (0, -14)
            ax.annotate(f'{m/ess0:.1f}$\\times$', (x, m), textcoords='offset points',
                        xytext=off, ha='center', fontsize=7.5, color='#2166ac')
            k += 1
    ax.set_xticks(xs); ax.set_xticklabels([f'{b:g}' for b in betas])
    ax.set_xlabel(r'ordering sharpness $\beta$   (0 = uniform, $<0$ = anti-greedy)')
    ax.set_title(f'({tag}) {title}', pad=4)
    ax.grid(alpha=0.25, lw=0.4)
    if logy:
        ax.set_yscale('log')


def fig_ordering(o5, o10, out):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.2, 3.3))
    dose(a1, o5, r'$5\times5$ ($N=25$, exact reference)', ann_from=4)
    dose(a2, o10, r'$10\times10$ ($N=100$, MCMC reference)', logy=True, tag='b',
         ann_from=4)
    a2.set_ylim(1.5e-4, 0.35)
    a1.set_ylabel(r'ESS / $K$')
    a2.legend(loc='lower right', frameon=False)
    fig.tight_layout()
    save(fig, out, 'fig_ordering')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='figdata')
    ap.add_argument('--out', default='fig')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    D = lambda f: pd.read_csv(os.path.join(args.data, f))
    fig_sweep(D('sweep_5x5.csv'), args.out)
    fig_energy(D('energy_5x5.csv'), args.out)
    fig_ordering(D('ordering_5x5.csv'), D('ordering_10x10.csv'), args.out)
