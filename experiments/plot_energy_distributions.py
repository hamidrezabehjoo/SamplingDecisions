# ================================================================
# Figure: energy-distribution comparison, 5x5 instance, K=S=2x10^4.
# Four panels (Uniform / MF / BP / LBP corrected samplers) vs the
# exact energy probability-mass distribution from full enumeration
# of the 2^25 states. Identical bins and axes across panels.
# ================================================================
import os
import sys
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from decisionflow import (
    IsingModel, ProductPrior, LocalBoltzmannPrior, alg1_sample,
)

K = S = 20000
SEED_ALG1 = 0          # first sweep seed (rng: seed*100 + 2*pi + 1)
CHUNK = 500
NBINS = 120
OUT = os.path.join(os.path.dirname(__file__))

# ---------------------------------------------------------------- model
t0 = time.time()
model = IsingModel.grid(5, 5, seed=42)
N = model.N
print(f"Ising 5x5, N={N}, states={2**N}", flush=True)

# ------------------------------------------------- exact energy law (2^25)
# E(sigma) = -sum J si sj - sum h si ; probabilities p ∝ exp(-E)
M = 1 << N
idx = np.arange(M, dtype=np.uint32)
t1 = np.empty(M, dtype=np.uint32)
t2 = np.empty(M, dtype=np.uint32)
F = np.empty(M, dtype=np.float64)
S_arr = np.zeros(M, dtype=np.float64)          # S = -E
sh = (N - 1 - np.arange(N)).astype(np.uint32)

def bit(a, out):
    np.right_shift(idx, sh[a], out=out)
    np.bitwise_and(out, 1, out=out)
    return out

for i, j, Jij in zip(model.ei, model.ej, model.ew):
    np.bitwise_xor(bit(i, t1), bit(j, t2), out=t1)
    np.multiply(t1, -2.0 * Jij, out=F)
    F += Jij
    S_arr += F
for i in range(N):
    np.multiply(bit(i, t1), 2.0 * model.h[i], out=F)
    S_arr += F
    S_arr -= model.h[i]
del idx, t1, t2, bit

E_all = -S_arr                                  # energies of all states
S_arr -= S_arr.max()
np.exp(S_arr, out=S_arr)
p_all = S_arr / S_arr.sum()                     # exact probabilities
logZ = float(np.log((S_arr * np.exp(-E_all.max() + E_all.max())).sum()))
del S_arr
print(f"enumeration done ({time.time()-t0:.0f}s), "
      f"E in [{E_all.min():.2f}, {E_all.max():.2f}]", flush=True)

# common bin grid
lo = np.floor(E_all.min() * 2) / 2 - 0.25
hi = np.ceil(E_all.max() * 2) / 2 + 0.25
edges = np.linspace(lo, hi, NBINS + 1)
centers = 0.5 * (edges[:-1] + edges[1:])

# exact energy PMF per bin (probability mass, not density)
bin_id = np.clip(np.searchsorted(edges, E_all) - 1, 0, NBINS - 1)
exact_pmf = np.bincount(bin_id, weights=p_all, minlength=NBINS)
del E_all, p_all, bin_id

# -------------------------------------------------- corrected samplers
order = list(range(N))
priors = [
    ("Uniform IOM",           ProductPrior.uniform(model),        0),
    ("Mean-field IOM",        ProductPrior.from_mean_field(model), 1),
    ("Belief-propagation IOM", ProductPrior.from_bp(model),        2),
    ("Local-Boltzmann prior", LocalBoltzmannPrior(model, order=order), 3),
]

exact_mean = float((exact_pmf * centers).sum())
exact_std = float(np.sqrt((exact_pmf * centers**2).sum() - exact_mean**2))
print(f"exact energy: mean={exact_mean:.3f}  std={exact_std:.3f}", flush=True)

sampler_pmf = {}
sampler_mean = {}
for name, prior, pi in priors:
    t1_ = time.time()
    rng = np.random.default_rng(SEED_ALG1 * 100 + 2 * pi + 1)
    paths, log_w = prior.sample(K, rng)
    ord_arg = prior.order if prior.requires_fixed_order else None
    samples, info = alg1_sample(paths, log_w, S, rng, order=ord_arg,
                                chunk=CHUNK, on_starvation="local_gibbs",
                                model=model, aggregate=True)
    Es = model.energy(samples)
    bid = np.clip(np.searchsorted(edges, Es) - 1, 0, NBINS - 1)
    sampler_pmf[name] = np.bincount(bid, minlength=NBINS) / S
    sampler_mean[name] = float(Es.mean())
    print(f"{name:26s} done ({time.time()-t1_:5.1f}s), "
          f"starved={info['n_starved']}, meanE={Es.mean():8.3f}", flush=True)

# ------------------------------------------------------------- plotting
plt.rcParams.update({
    "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "legend.fontsize": 7.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.linewidth": 0.7, "pdf.fonttype": 42,
})
COLORS = {"Uniform IOM": "#7f7f7f", "Mean-field IOM": "#1f77b4",
          "Belief-propagation IOM": "#d62728", "Local-Boltzmann prior": "#ff9900"}

fig, axes = plt.subplots(2, 2, figsize=(6.5, 4.3), sharex=True, sharey=True)
tags = ["(a)", "(b)", "(c)", "(d)"]
for ax, ((name, _, _), tag) in zip(axes.flat, zip(priors, tags)):
    c = COLORS[name]
    ax.bar(centers, exact_pmf, width=edges[1] - edges[0], color="0.25",
           alpha=0.30, label="exact (enumeration)", zorder=1)
    ax.step(centers, exact_pmf, where="mid", color="0.15", lw=1.0, zorder=2)
    ax.step(centers, sampler_pmf[name], where="mid", color=c, lw=1.4,
            label="Algorithm 1 samples", zorder=3)
    ax.set_title(f"{tag} {name}", loc="left")
    ax.text(0.985, 0.965,
            f"$\\langle E\\rangle$ = {sampler_mean[name]:.2f}\n"
            f"exact $\\langle E\\rangle$ = {exact_mean:.2f}",
            transform=ax.transAxes, ha="right", va="top", fontsize=7,
            color="0.25", linespacing=1.4)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(lo, hi)
    ax.set_ylim(0, 1.06 * max(exact_pmf.max(),
                              max(p.max() for p in sampler_pmf.values())))
for ax in axes[-1]:
    ax.set_xlabel(r"energy $E(\sigma)$")
for ax in axes[:, 0]:
    ax.set_ylabel("probability mass per bin")
handles, labels = axes.flat[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False,
           bbox_to_anchor=(0.5, 1.03))
fig.tight_layout(rect=(0, 0, 1, 0.97))
fig.savefig(os.path.join(OUT, "fig_energy_distributions_5x5.pdf"),
            bbox_inches="tight")
fig.savefig(os.path.join(OUT, "fig_energy_distributions_5x5.png"),
            dpi=200, bbox_inches="tight")
import csv
with open(os.path.join(OUT, "fig_energy_distributions_5x5.csv"), "w",
          newline="") as fh:
    wr = csv.writer(fh)
    wr.writerow(["bin_left", "bin_right", "exact_pmf"] +
                [n for n, _, _ in priors])
    for b in range(NBINS):
        wr.writerow([edges[b], edges[b + 1], exact_pmf[b]] +
                    [sampler_pmf[n][b] for n, _, _ in priors])
print("figures + csv written", flush=True)
