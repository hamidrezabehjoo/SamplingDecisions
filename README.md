# Sampling Decisions

**Exact sequential sampling from discrete Boltzmann distributions by
correcting proposal priors with a Doob h-transform — and a no-go theorem
showing that, once the correction is exact, only the *visiting order* of the
prior survives.**

Reference implementation of the experiments in

> H. Behjoo, M. Chertkov. *Sampling Decisions: Exact Simulation of Discrete
> Boltzmann Distributions via Corrected Proposal Priors.*
> arXiv:2503.14549.

The problem: draw exact samples from an Ising Gibbs distribution
p(σ) ∝ exp(−E(σ)) on a general graph, at finite compute. The approach:
sample K proposal paths from a cheap autoregressive prior, then solve a
small convex program (Algorithm 1) that re-weights and selects paths so the
output is exactly Gibbs — no MCMC burn-in, no learned components.

## What is in the paper (and reproduced here)

1. **Convolution solution / optimal twist.** The path-reweighting step is
   the endpoint-KL projection of the proposal onto the target — equivalently
   the optimal twisting potential of sequential Monte Carlo, computed
   exactly in discrete time.
2. **No-go theorem (singleton cancellation).** If the prior assigns
   spins in a fixed order with site-local conditional probabilities, exact
   correction *erases all dependence on those probabilities*: every
   product prior induces the same corrected sampler. The only design
   choice that survives exact correction is the **visiting order**.
3. **Ordering as a lever.** Making the visit order adaptive —
   p(next site a | partial state) ∝ exp(β·|h^loc_a|), visiting the most
   constrained site first — improves effective sample size (ESS) monotonically in β:
   2.4× over uniform order at N=25 (exact reference) and 18× at N=100
   (MCMC reference), saturating at the greedy limit β→∞. Anti-greedy
   orderings (β<0) degrade ESS below uniform, as predicted.
4. **LBP prior with energy absorption.** A loopy-BP-informed local
   Boltzmann prior whose importance weights telescope:
   log w = Σ_t log 2cosh(h^loc_t) along the realized order, giving an
   exact per-order-law identity E_proposal[w] = Z used as a numerical
   exactness gate in every experiment.

## Install

Pure NumPy/SciPy; Python ≥ 3.10.

```bash
git clone https://github.com/hamidrezabehjoo/SamplingDecisions.git
cd SamplingDecisions
pip install -r requirements.txt
python tests/test_df.py        # deterministic correctness tests (~30 s)
```

## Quickstart

```python
import numpy as np
from decisionflow import IsingModel, LocalBoltzmannPrior, alg1_sample

model = IsingModel.grid(5, 5, seed=42)          # N=25 Ising grid, +/-J
prior = LocalBoltzmannPrior(model, order=list(range(model.N)))

rng = np.random.default_rng(0)
paths, log_w = prior.sample(K=5000, rng=rng)    # K proposal paths
samples, info = alg1_sample(paths, log_w, S=5000, rng=rng,
                            order=prior.order, model=model)
# `samples` are exact Gibbs draws; ESS and diagnostics in `info`.
```

## Reproducing the paper figures

One driver generates every dataset (CSVs land in `figdata/`; each stage
skips itself if its output exists, so interruptions are free):

```bash
bash experiments/make_figure_data.sh        # ~1.5-2 h total
```

| Stage | Output | Content | Paper item |
|-------|--------|---------|------------|
| 1 | `sweep_5x5.csv` | S=K ∈ {10³, 5·10³, 2·10⁴} finite-budget sweep, exact 2²⁵ reference | Fig. 1a |
| 2 | `energy_5x5.csv` | Exact energy pmf vs sampler histograms | Fig. 1b |
| 3 | `ordering_5x5.csv` | Signed-β dose response, β ∈ {−16,…,64} + fixed order, exact reference | Fig. 2a |
| 4 | `ordering_10x10.csv` | β ∈ {0,…,64} + fixed order at N=100, MCMC reference | Fig. 2b |

Individual stages can be run directly, e.g.

```bash
python experiments/run_ordering_study.py --grid 5 --K 20000 --S 20000 \
    --seeds 3 --betas -16 -4 0 1 2 4 16 32 64 --out figdata/ordering_5x5
```

Every run prints an exactness gate (per-arm log Z estimate vs the exact or
cross-arm reference) and the pre-registered kill criterion for the ordering
lever (best adaptive ESS/K vs uniform, threshold 2×). All runs are
deterministic given the seeds; reference moments are cached in
`*_ref.npz` files.

## Repository layout

```
decisionflow/            the library
  ising.py               IsingModel, exact enumeration, ExactReference (N <= 26)
  solvers.py             mean-field and loopy-BP marginals
  priors.py              Product / LocalBoltzmann proposal priors
  df.py                  exact_sample, Algorithm 1 (finite-K correction)
  mcmc.py                Metropolis reference sampler
  metrics.py             delta1, delta2, KL proxy, NPLL
experiments/
  make_figure_data.sh    one-command reproduction of all figure data
  run_ordering_study.py  ordering-policy experiment (Thm 3 lever, any grid size)
  run_sk_sweep.py        generic finite-budget S=K sweep
  run_5x5.py             paper configuration of the sweep
  plot_energy_distributions.py   exact pmf vs sampler energy histograms
  mcmc_fast.py           checkerboard MCMC reference for large grids
tests/test_df.py         correctness tests vs exact enumeration
```

## Citation

```bibtex
@article{behjoo2025sampling,
  title   = {Sampling Decisions: Exact Simulation of Discrete {B}oltzmann
             Distributions via Corrected Proposal Priors},
  author  = {Behjoo, Hamidreza and Chertkov, Michael},
  journal = {arXiv:2503.14549},
  year    = {2025}
}
```

## License

MIT (see LICENSE).
