# ================================================================
# 15x15 Ising at the LEAPS benchmark point:
#   J = 1, mu = 0, beta = 0.4407 (2D critical temperature), N = 225.
#   Target: rho(x) ∝ exp(-beta*H), H = -J*sum_{<ij>} x_i x_j.
#   Our model absorbs beta into the couplings: E = beta*H, J_eff = 0.4407.
#
# Question: does the LBP prior + Algorithm 1 stay alive at N=225?
#   - headline metric: ESS/K of the importance weights (LEAPS: ~68%)
#   - observables vs long-run Glauber reference: magnetization
#     histogram, connected 2-pt correlation G(r), mean energy
#
# Smoke test (as run here):
#   python3 run_15x15_leaps.py --K 20000 --S 1000 \
#       --mcmc-chains 2000 --mcmc-burn 2000 --mcmc-blocks 60 --mcmc-thin 30
# Full run for the user's machine (suggested):
#   python3 run_15x15_leaps.py --K 200000 --S 20000 \
#       --mcmc-chains 4000 --mcmc-burn 20000 --mcmc-blocks 250 --mcmc-thin 100
# ================================================================
import argparse
import os
import sys
import time
import csv

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

from decisionflow import IsingModel, ProductPrior, LocalBoltzmannPrior, alg1_sample
from mcmc_fast import CheckerboardMCMC, block_moments, block_energy

L = 15
BETA = 0.4407          # critical inverse temperature (J = 1)
J_EFF = BETA * 1.0     # absorbed into our energy units
R_MAX = 7              # G(r) for r = 1..R_MAX (Manhattan distance)


def make_leaps_model():
    """15x15 lattice, open boundaries, uniform J = beta_c, h = 0."""
    N = L * L
    edges = []
    for r in range(L):
        for c in range(L):
            i = r * L + c
            if c + 1 < L:
                edges.append((i, i + 1, J_EFF))
            if r + 1 < L:
                edges.append((i, i + L, J_EFF))
    return IsingModel.from_edges(N, np.zeros(N), edges)


def dist_matrix():
    """Manhattan distance on the LxL open lattice, (N,N) int."""
    r = np.arange(L * L) // L
    c = np.arange(L * L) % L
    return np.abs(r[:, None] - r[None, :]) + np.abs(c[:, None] - c[None, :])


def observables(samples, model, dist, m_ref=None):
    """Magnetization M = mean(sigma) per sample, G(r), <H>."""
    m, c = block_moments(samples)
    cc = c - np.outer(m, m)                      # connected correlations
    G = np.array([cc[dist == r].mean() for r in range(1, R_MAX + 1)])
    M = samples.mean(axis=1)                     # (S,) magnetization
    H = block_energy(samples, model) / BETA      # back to H units (J=1)
    return dict(M=M, G=G, meanH=float(H.mean()), m=m, c=c)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, default=20000, help="prior paths")
    ap.add_argument("--S", type=int, default=1000, help="Alg1 posterior samples")
    ap.add_argument("--mcmc-chains", type=int, default=2000)
    ap.add_argument("--mcmc-burn", type=int, default=2000)
    ap.add_argument("--mcmc-blocks", type=int, default=60)
    ap.add_argument("--mcmc-thin", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-alg1", action="store_true")
    ap.add_argument("--skip-mcmc", action="store_true")
    ap.add_argument("--out", default="alg1_15x15_leaps")
    args = ap.parse_args()
    t_start = time.time()

    model = make_leaps_model()
    N = model.N
    dist = dist_matrix()
    print(f"LEAPS benchmark point: {L}x{L} (N={N}), J=1, mu=0, "
          f"beta={BETA}  (Onsager <H>/N = {-np.sqrt(2):.4f} at Tc)", flush=True)

    # ------------------------------------------------- MCMC reference
    ref = None
    if not args.skip_mcmc:
        t0 = time.time()
        mc = CheckerboardMCMC(model, args.mcmc_chains,
                              np.random.default_rng(args.seed + 11),
                              shape=(L, L))
        s_ref = mc.run(args.mcmc_burn, args.mcmc_blocks, args.mcmc_thin,
                       callback=lambda b: print(
                           f"  mcmc block {b}/{args.mcmc_blocks} "
                           f"({time.time()-t0:.0f}s)", flush=True))
        ref = observables(s_ref, model, dist)
        # equilibration check: split-half on G(1) and <H>
        h2 = len(s_ref) // 2
        ra = observables(s_ref[:h2], model, dist)
        rb = observables(s_ref[h2:], model, dist)
        print(f"MCMC ref: <H>={ref['meanH']:.2f} (<H>/N={ref['meanH']/N:.4f})  "
              f"G(1)={ref['G'][0]:.4f}  split-half: dG1="
              f"{abs(ra['G'][0]-rb['G'][0]):.4f}, d<H>="
              f"{abs(ra['meanH']-rb['meanH']):.3f}  "
              f"[{time.time()-t0:.0f}s]", flush=True)
        del s_ref, ra, rb

    # ------------------------------------------------- priors: ESS/K
    order = list(range(N))
    priors = [("Uniform", ProductPrior.uniform(model), 0),
              ("LBP", LocalBoltzmannPrior(model, order=order), 3)]
    rows = []
    saved = {}
    for name, prior, pi in priors:
        t1 = time.time()
        rng = np.random.default_rng(args.seed * 100 + 2 * pi + 1)
        paths, log_w = prior.sample(args.K, rng)
        lw = log_w - log_w.max()
        w = np.exp(lw)
        ess = (w.sum() ** 2) / (w @ w)
        row = dict(method=name, K=args.K, S=0, ess=int(round(ess)),
                   ess_over_k=ess / args.K, meanH=np.nan, G1=np.nan,
                   starved=0, seconds=round(time.time() - t1, 1))
        print(f"{name:9s} prior: ESS={ess:.0f}/{args.K} "
              f"(ESS/K={100*ess/args.K:.2f}%)  [{row['seconds']}s]", flush=True)

        # --------------------------------------------- Alg1 with this prior
        if name == "LBP" and not args.skip_alg1 and args.S > 0:
            t2 = time.time()
            samples, info = alg1_sample(
                paths, log_w, args.S, rng, order=prior.order,
                chunk=500, on_starvation="local_gibbs",
                model=model, aggregate=True)
            obs = observables(samples, model, dist)
            row.update(S=args.S, meanH=obs["meanH"], G1=obs["G"][0],
                       starved=int(info["n_starved"]),
                       seconds=round(time.time() - t1, 1))
            saved["alg1_M"] = obs["M"]
            saved["alg1_G"] = obs["G"]
            print(f"  LBP-Alg1: S={args.S}, <H>={obs['meanH']:.2f}, "
                  f"G(1)={obs['G'][0]:.4f}, starved={info['n_starved']} "
                  f"[{time.time()-t2:.0f}s]", flush=True)
            del samples
        rows.append(row)
        saved[f"{name.lower()}_logw"] = log_w
        del paths, log_w, w

    if ref is not None:
        saved["ref_M"] = ref["M"]
        saved["ref_G"] = ref["G"]
        print(f"\n=== observables vs reference ===", flush=True)
        print(f"G(r):  r=1..{R_MAX}", flush=True)
        print(f"  ref : " + " ".join(f"{g:.4f}" for g in ref["G"]), flush=True)
        if "alg1_G" in saved:
            print(f"  alg1: " + " ".join(f"{g:.4f}" for g in saved["alg1_G"]),
                  flush=True)
        print(f"<H>: ref={ref['meanH']:.2f}" +
              (f"  alg1={rows[-1]['meanH']:.2f}" if not np.isnan(rows[-1].get('meanH', np.nan)) else ""),
              flush=True)
        print(f"<|M|>: ref={np.abs(ref['M']).mean():.4f}" +
              (f"  alg1={np.abs(saved['alg1_M']).mean():.4f}" if "alg1_M" in saved else ""),
              flush=True)

    with open(args.out + ".csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    np.savez_compressed(args.out + ".npz", **saved)
    print(f"written: {args.out}.csv / {args.out}.npz  "
          f"(total {time.time()-t_start:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
