# ================================================================
# 10x10 Ising (N=100): can Algorithm 1 survive?  (memory-safe version)
#  - vectorized checkerboard Metropolis reference (QA'd vs exact 5x5)
#  - ESS/K for Uniform/MF/BP/LBP priors at N=100
#  - samplers scored vs MCMC: d1, d2, mean|dm|, mean|dc|, <E>
# ================================================================
import os
import sys
import time
import csv

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from decisionflow import (
    IsingModel, ExactReference, ProductPrior, LocalBoltzmannPrior,
    alg1_sample,
)
from decisionflow.metrics import delta1, delta2


class CheckerboardMCMC:
    """Vectorized checkerboard Metropolis; C parallel chains."""

    def __init__(self, model: IsingModel, n_chains: int, rng):
        self.model = model
        self.C = n_chains
        self.rng = rng
        self.state = rng.choice([-1, 1], size=(n_chains, model.N)).astype(np.int8)
        n = int(round(model.N ** 0.5))
        r = np.arange(model.N) // n
        c = np.arange(model.N) % n
        self.sub = [np.where((r + c) % 2 == p)[0] for p in (0, 1)]
        self.ei = np.asarray(model.ei)
        self.ej = np.asarray(model.ej)
        self.ew = np.asarray(model.ew, dtype=np.float64)
        self.h = np.asarray(model.h, dtype=np.float64)

    def _local_field(self):
        f = np.broadcast_to(self.h, (self.C, self.model.N)).copy()
        np.add.at(f, (slice(None), self.ei), self.state[:, self.ej] * self.ew)
        np.add.at(f, (slice(None), self.ej), self.state[:, self.ei] * self.ew)
        return f

    def sweep(self):
        f = self._local_field()
        for k, sites in enumerate(self.sub):
            s = self.state[:, sites].astype(np.float64)
            dE = 2.0 * s * f[:, sites]
            logu = np.log(self.rng.random(s.shape))
            self.state[:, sites] = np.where(
                (dE <= 0) | (logu < -dE), -s, s).astype(np.int8)
            if k == 0:
                f = self._local_field()

    def run(self, burn_sweeps, n_blocks, thin, callback=None):
        for _ in range(burn_sweeps):
            self.sweep()
        out = np.empty((n_blocks * self.C, self.model.N), dtype=np.int8)
        for b in range(n_blocks):
            for _ in range(thin):
                self.sweep()
            out[b * self.C:(b + 1) * self.C] = self.state
            if callback and (b + 1) % max(1, n_blocks // 4) == 0:
                callback(b + 1)
        return out


def block_moments(samples, block=100_000):
    """Memory-safe (N,) magnetizations and (N,N) correlations."""
    N = samples.shape[1]
    msum = np.zeros(N)
    csum = np.zeros((N, N))
    for lo in range(0, len(samples), block):
        s = np.asarray(samples[lo:lo + block], dtype=np.float64)
        msum += s.sum(axis=0)
        csum += s.T @ s
    n = len(samples)
    return msum / n, csum / n


def block_energy(samples, model, block=50_000):
    out = np.empty(len(samples))
    for lo in range(0, len(samples), block):
        out[lo:lo + block] = model.energy(samples[lo:lo + block])
    return out


def all_metrics(samples, ref_m, ref_c, model):
    m, c = block_moments(samples)
    return dict(d1=delta1(m, ref_m), d2=delta2(c, ref_c),
                l1m=float(np.mean(np.abs(m - ref_m))),
                l1c=float(np.mean(np.abs(c - ref_c))),
                meanE=float(block_energy(samples, model).mean()))


print("=" * 72, flush=True)
print("QA: checkerboard MCMC vs EXACT 5x5 enumeration", flush=True)
t0 = time.time()
model5 = IsingModel.grid(5, 5, seed=42)
ref5 = ExactReference(model5)
mc5 = CheckerboardMCMC(model5, n_chains=2000, rng=np.random.default_rng(7))
s5 = mc5.run(burn_sweeps=200, n_blocks=100, thin=2)
m5, c5 = block_moments(s5)
print(f"5x5 MCMC self-check: d1={delta1(m5, ref5.mag):.4f}  "
      f"d2={delta2(c5, ref5.corr):.4f}  [{time.time()-t0:.0f}s]", flush=True)
del model5, ref5, mc5, s5, m5, c5

print("=" * 72, flush=True)
print("10x10 reference: long checkerboard MCMC", flush=True)
t0 = time.time()
model = IsingModel.grid(10, 10, seed=42)
N = model.N
mc = CheckerboardMCMC(model, n_chains=4000, rng=np.random.default_rng(11))
s10 = mc.run(burn_sweeps=5000, n_blocks=300, thin=20,   # 1.2M samples
             callback=lambda b: print(f"  ...block {b}/300 "
                                      f"({time.time()-t0:.0f}s)", flush=True))
m10, c10 = block_moments(s10)
E10 = block_energy(s10, model)
print(f"reference <E>={E10.mean():.3f} (std {E10.std():.3f}) "
      f"[{time.time()-t0:.0f}s]", flush=True)
# split-half noise floor of the reference itself
half = len(s10) // 2
na = all_metrics(s10[:half], *block_moments(s10[half:]), model)
print(f"reference split-half noise: d1={na['d1']:.4f} d2={na['d2']:.4f} "
      f"l1m={na['l1m']:.4f} l1c={na['l1c']:.4f}", flush=True)
del s10, E10

print("=" * 72, flush=True)
print("Algorithm 1 at N=100, K=2x10^4 prior paths, S=5x10^3 samples", flush=True)
K, S, CHUNK = 20000, 5000, 500
order = list(range(N))
priors = [
    ("Uniform-Alg1", ProductPrior.uniform(model),          0),
    ("MF-Alg1",      ProductPrior.from_mean_field(model),  1),
    ("BP-Alg1",      ProductPrior.from_bp(model),          2),
    ("LBP-Alg1",     LocalBoltzmannPrior(model, order=order), 3),
]

rows = []
for name, prior, pi in priors:
    t1 = time.time()
    rng = np.random.default_rng(0 * 100 + 2 * pi + 1)
    paths, log_w = prior.sample(K, rng)
    lw = log_w - log_w.max()
    w = np.exp(lw)
    ess = (w.sum() ** 2) / (w @ w)
    ord_arg = prior.order if prior.requires_fixed_order else None
    samples, info = alg1_sample(paths, log_w, S, rng, order=ord_arg,
                                chunk=CHUNK, on_starvation="local_gibbs",
                                model=model, aggregate=True)
    met = all_metrics(samples, m10, c10, model)
    row = dict(method=name, ess_over_k=ess / K, **met,
               starved=int(info["n_starved"]),
               seconds=round(time.time() - t1, 1))
    rows.append(row)
    print(f"{name:14s} ESS/K={row['ess_over_k']:.2e} d1={row['d1']:.3f} "
          f"d2={row['d2']:.3f} l1m={row['l1m']:.4f} l1c={row['l1c']:.4f} "
          f"<E>={row['meanE']:.2f} starved={row['starved']} "
          f"[{row['seconds']}s]", flush=True)
    del samples, paths, log_w, w

with open(os.path.join(os.path.dirname(__file__), "alg1_10x10.csv"), "w",
          newline="") as fh:
    wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    wr.writeheader()
    wr.writerows(rows)
print("csv written", flush=True)
