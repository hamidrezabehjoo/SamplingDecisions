#!/usr/bin/env python3
# ================================================================
# Tier-1 ordering-policy experiment (DecisionFlow revision).
#
# QUESTION (PNAS R1/R2 shared point): the no-go theorem annihilates the
# mark kernel of any product prior; the ordering law nu is the only
# proposal-side lever that survives at the population level.  Does nu
# change finite-K efficiency?
#
# ARMS (LBP marks fixed; proposal order law = sampler order law):
#   fixed    : canonical order 0..N-1            (paper's Table-1 arm)
#   beta = 0 : uniform random order
#   beta = b : |h_loc|-adaptive order, p(a) ~ exp(b * |h_loc_a|)
#              (b -> infinity = greedy "most constrained first")
#
# EXACTNESS IDENTITY (any order law nu, route law = proposal order law):
#   log w(path) = sum_t log 2 cosh(h_loc_t)          [node factors cancel]
#   E_proposal[w] = Z                                [exact, any nu]
# Both arms are therefore exact at the population level; only the
# finite-K weight degeneracy (ESS) and accuracy differ.
#
# PRE-REGISTERED PRIMARY ENDPOINT (revision gate 2):
#   r = max_b ESS/K(b) / ESS/K(beta=0) at 5x5, K = S = 2e4.
#   KILL CRITERION: r < 2  ->  ordering claim dead; ship theory-note-only.
#
# COMMANDS
#   smoke test (30 s, 3x3, exact checks):
#     python experiments/run_ordering_study.py --smoke
#   decisive run (5x5, exact reference):
#     python experiments/run_ordering_study.py --grid 5 --K 20000 --S 20000 \
#         --seeds 3 --betas 0 1 2 4 16 --out ordering_5x5
#   scale check (10x10, checkerboard-MCMC reference):
#     python experiments/run_ordering_study.py --grid 10 --K 20000 --S 20000 \
#         --seeds 3 --betas 0 4 --out ordering_10x10
# ================================================================
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from decisionflow import (
    IsingModel,
    Enumeration,
    ExactReference,
    LocalBoltzmannPrior,
    alg1_sample,
    metrics,
)
from decisionflow.df import aggregate_paths

from mcmc_fast import CheckerboardMCMC, block_moments

_EPS = 1e-12


# ---------------------------------------------------------------------------
# LBP proposal with a sequential order law nu
# ---------------------------------------------------------------------------
def sample_lbp_ordered(model, K, beta, rng):
    """K LBP paths under the order law  p(a) ~ exp(beta * |h_loc_a|).

    beta = 0 reduces to uniform random order.  Spins are drawn from the
    heat-bath conditional on revealed neighbors, exactly as in
    LocalBoltzmannPrior; by the order-free energy-absorption identity the
    importance weight is log w = sum_t log 2 cosh(h_loc_t) regardless of
    the order law (node-selection probabilities cancel against the matched
    route law).

    Returns paths (K, N) int8, log_w (K,) float64.
    """
    N = model.N
    J = model.J                                   # (N, N) dense, N <= 225 here
    h = model.h
    paths = np.zeros((K, N), dtype=np.int8)
    assigned = np.zeros((K, N), dtype=bool)
    f = np.broadcast_to(h, (K, N)).copy()         # fields from assigned spins
    log_w = np.zeros(K)
    rows = np.arange(K)

    for _ in range(N):
        logits = np.where(assigned, -np.inf, beta * np.abs(f))
        g = logits - np.log(-np.log(rng.random((K, N))))   # Gumbel-argmax
        a = np.argmax(g, axis=1)                  # next node per path
        hloc = f[rows, a]
        p_plus = np.clip(1.0 / (1.0 + np.exp(-2.0 * hloc)), _EPS, 1.0 - _EPS)
        s = np.where(rng.random(K) < p_plus, np.int8(1), np.int8(-1))
        paths[rows, a] = s
        assigned[rows, a] = True
        log_w += np.logaddexp(hloc, -hloc)        # log 2 cosh(h_loc)
        f += s[:, None].astype(np.float64) * J[a] # rank-1 field update
    return paths, log_w


# ---------------------------------------------------------------------------
# Algorithm 1 with a state-dependent node policy (same order law as proposal)
# ---------------------------------------------------------------------------
def alg1_sample_policy(paths, log_w, S, rng, model, beta, chunk=1000,
                       on_starvation="local_gibbs"):
    """Alg 1 where each posterior sample picks its next node by
    p(a) ~ exp(beta * |h_loc_a(state)|)  (beta = 0 -> uniform).

    Weight mechanics identical to decisionflow.df.alg1_sample: decision
    weights are residual sums of the normalized path weights over the
    active (prefix-consistent) path set; grouped gemv per chosen node.
    """
    paths, log_w = aggregate_paths(paths, log_w)   # exact identity
    K, N = paths.shape
    lw = log_w - (log_w.max() + np.log(np.exp(log_w - log_w.max()).sum()))
    w = np.exp(lw)                                  # sums to 1
    W = np.stack([w * (paths[:, i] == -1) for i in range(N)] +
                 [w * (paths[:, i] == 1) for i in range(N)], axis=0)
    J, h = model.J, model.h

    samples = np.zeros((S, N), dtype=np.int8)
    n_starved = 0
    done = 0
    while done < S:
        B = min(chunk, S - done)
        active = np.ones((B, K))
        states = np.zeros((B, N), dtype=np.int8)    # 0 = unassigned
        assigned = np.zeros((B, N), dtype=bool)
        f = np.broadcast_to(h, (B, N)).copy()
        total = np.full(B, w.sum())
        rows = np.arange(B)

        for _ in range(N):
            logits = np.where(assigned, -np.inf, beta * np.abs(f))
            g = logits - np.log(-np.log(rng.random((B, N))))
            nodes = np.argmax(g, axis=1)            # per-sample next node
            w_pos = np.empty(B)
            for i in np.unique(nodes):              # grouped gemv per node
                idx = nodes == i
                w_pos[idx] = active[idx] @ W[N + i]
            w_neg = np.maximum(total - w_pos, 0.0)

            starved = total <= 0.0
            if starved.any():                       # local-Gibbs fallback
                n_starved += int(starved.sum())
                idx_b = np.where(starved)[0]
                ib = nodes[idx_b]
                h_loc = h[ib] + np.einsum("bi,bi->b",
                                          states[idx_b].astype(np.float64),
                                          J[:, ib].T)
                w_neg[idx_b] = np.exp(-h_loc)
                w_pos[idx_b] = np.exp(h_loc)
                total[idx_b] = w_neg[idx_b] + w_pos[idx_b]

            p_pos = w_pos / np.where(total > 0, total, 1.0)
            plus = rng.random(B) < p_pos
            s = np.where(plus, np.int8(1), np.int8(-1))
            states[rows, nodes] = s
            assigned[rows, nodes] = True
            # active &= (path spin at the chosen node == s), per sample:
            choose = paths[:, nodes].T                # (B, K) paths[k, nodes[b]]
            active = active * (choose == s[:, None])
            total = np.where(plus, w_pos, w_neg)
            f += s[:, None].astype(np.float64) * J[nodes]
        samples[done:done + B] = states
        done += B
    return samples, {"n_starved": n_starved, "n_unique": K}


# ---------------------------------------------------------------------------
# References with npz caching
# ---------------------------------------------------------------------------
class _Ref:
    def __init__(self, mag, corr, logZ=None):
        self.mag, self.corr, self.logZ = mag, corr, logZ


def get_reference(model, grid, args, cache):
    if os.path.exists(cache):
        z = np.load(cache)
        return _Ref(z["mag"], z["corr"], float(z["logZ"]) if z["logZ"] else None)
    if model.N <= 26:
        t0 = time.time()
        ref = ExactReference(model)               # bit-level 2^25, ~1-2 min
        mag, corr, logZ = ref.mag, ref.corr, ref.logZ
        print(f"[ref] ExactReference N={model.N} ({time.time()-t0:.0f}s), "
              f"logZ={logZ:.6f}", flush=True)
    else:
        t0 = time.time()
        mc = CheckerboardMCMC(model, args.mcmc_chains,
                              np.random.default_rng(7), shape=(grid, grid))
        samp = mc.run(args.mcmc_burn, args.mcmc_blocks, args.mcmc_thin,
                      callback=lambda b: print(f"[ref] MCMC block {b}",
                                               flush=True))
        mag, corr = block_moments(samp)
        # split-half noise estimate on the magnetizations
        h1, h2 = samp[: len(samp) // 2], samp[len(samp) // 2:]
        m1, _ = block_moments(h1)
        m2, _ = block_moments(h2)
        print(f"[ref] CheckerboardMCMC {len(samp)} samples "
              f"({time.time()-t0:.0f}s), split-half l1|dm|="
              f"{np.abs(m1 - m2).mean():.5f}", flush=True)
        logZ = None
    np.savez(cache, mag=mag, corr=corr, logZ=logZ if logZ else 0.0)
    return _Ref(mag, corr, logZ)


# ---------------------------------------------------------------------------
# One arm, one seed
# ---------------------------------------------------------------------------
def run_arm(model, ref, arm, beta, K, S, seed, chunk):
    rng_p = np.random.default_rng(seed * 1000 + 31)
    rng_s = np.random.default_rng(seed * 1000 + 97)
    t0 = time.time()
    if arm == "fixed":
        prior = LocalBoltzmannPrior(model, order=list(range(model.N)))
        paths, log_w = prior.sample(K, rng_p)
        post, info = alg1_sample(paths, log_w, S, rng_s, order=prior.order,
                                 chunk=chunk, model=model, aggregate=True,
                                 on_starvation="local_gibbs")
    else:
        paths, log_w = sample_lbp_ordered(model, K, beta, rng_p)
        post, info = alg1_sample_policy(paths, log_w, S, rng_s, model, beta,
                                        chunk=chunk)
    lw = log_w - log_w.max()
    w_abs = np.exp(lw)
    ess = float(w_abs.sum() ** 2 / np.exp(2 * lw).sum())
    logZ_hat = float(log_w.max() + np.log(np.exp(lw).mean()))
    vals = metrics.evaluate(post, model, ref)
    E = model.energy(post)
    return dict(ess=ess, ess_over_K=ess / K, logZ_hat=logZ_hat,
                delta1=vals["delta1"], delta2=vals["delta2"],
                meanE=float(E.mean()), stdE=float(E.std()),
                n_starved=info["n_starved"], n_unique=info["n_unique"],
                seconds=time.time() - t0), E


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", type=int, default=5,
                    help="linear grid size (any int; N=grid^2, exact ref if N<=26)")
    ap.add_argument("--K", type=int, default=20000)
    ap.add_argument("--S", type=int, default=20000)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--betas", type=float, nargs="+", default=[0, 1, 2, 4, 16])
    ap.add_argument("--chunk", type=int, default=1000)
    ap.add_argument("--model-seed", type=int, default=42)
    ap.add_argument("--mcmc-chains", type=int, default=4000)
    ap.add_argument("--mcmc-burn", type=int, default=5000)
    ap.add_argument("--mcmc-blocks", type=int, default=300)
    ap.add_argument("--mcmc-thin", type=int, default=20)
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.grid, args.K, args.S = 3, 2000, 2000
        args.seeds, args.betas = 2, [0.0, 2.0, 8.0]
        args.out = "ordering_smoke"
    if args.out is None:
        args.out = f"ordering_{args.grid}x{args.grid}"

    model = IsingModel.grid(args.grid, args.grid, seed=args.model_seed)
    print(f"Ising {args.grid}x{args.grid}  N={model.N}  K={args.K} "
          f"S={args.S}  seeds={args.seeds}  betas={args.betas} + fixed",
          flush=True)
    ref = get_reference(model, args.grid, args,
                        cache=f"{args.out}_ref.npz")

    arms = [("fixed", None)] + [("adaptive", b) for b in args.betas]
    rows, energies = [], {}
    for arm, beta in arms:
        for seed in range(args.seeds):
            r, E = run_arm(model, ref, arm, beta, args.K, args.S, seed,
                           args.chunk)
            r.update(arm=arm, beta=beta if beta is not None else -1,
                     seed=seed, K=args.K, S=args.S, N=model.N)
            rows.append(r)
            energies[f"{arm}_{beta}_{seed}"] = E
            print(f"{arm:>9} beta={r['beta']:>5} seed={seed}  "
                  f"ESS/K={r['ess_over_K']:.4f}  d1={r['delta1']:.4f}  "
                  f"d2={r['delta2']:.4f}  <E>={r['meanE']:.3f}  "
                  f"logZhat={r['logZ_hat']:.3f}  starved={r['n_starved']}  "
                  f"({r['seconds']:.0f}s)", flush=True)

    # ---- exactness gate: E_proposal[w] = Z -------------------------------
    if ref.logZ is not None:
        print(f"\n[gate] exact logZ = {ref.logZ:.4f}; per-arm logZ_hat:",
              flush=True)
        for r in rows:
            z = abs(r["logZ_hat"] - ref.logZ)
            flag = "OK" if z < 0.05 else "CHECK"
            print(f"  {r['arm']:>9} beta={r['beta']:>5} seed={r['seed']}: "
                  f"{r['logZ_hat']:.4f}  |d|={z:.4f} [{flag}]", flush=True)
    else:
        base = [r for r in rows if r["arm"] == "fixed"]
        if base:
            zb = np.mean([r["logZ_hat"] for r in base])
            dev = max(abs(r["logZ_hat"] - zb) for r in rows)
            print(f"\n[gate] no exact logZ at N={model.N}; max cross-arm "
                  f"|logZ_hat - fixed-arm mean| = {dev:.4f} "
                  f"(should be << 1)", flush=True)

    # ---- pre-registered kill criterion ------------------------------------
    uni = [r["ess_over_K"] for r in rows if r["arm"] == "adaptive"
           and r["beta"] == 0]
    if uni and any(b > 0 for b in args.betas):
        ess0 = np.mean(uni)
        print(f"\n[primary endpoint] ESS/K ratio vs uniform order "
              f"(kill if best < 2x):", flush=True)
        for b in sorted({r["beta"] for r in rows if r["arm"] == "adaptive"
                         and r["beta"] > 0}):
            rb = np.mean([r["ess_over_K"] for r in rows
                          if r["arm"] == "adaptive" and r["beta"] == b])
            print(f"  beta={b:>5}: ESS/K={rb:.4f}  ratio={rb/ess0:.2f}x",
                  flush=True)
        best = max(np.mean([r["ess_over_K"] for r in rows
                            if r["arm"] == "adaptive" and r["beta"] == b])
                   for b in args.betas if b > 0)
        verdict = "ALIVE" if best / ess0 >= 2.0 else "DEAD (r < 2x)"
        print(f"[verdict] ordering lever at N={model.N}, K={args.K}: "
              f"{verdict}", flush=True)

    import csv
    with open(f"{args.out}.csv", "w", newline="") as fh:
        wcsv = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wcsv.writeheader()
        wcsv.writerows(rows)
    np.savez(f"{args.out}.npz", **energies)
    print(f"\nTable -> {args.out}.csv   energies -> {args.out}.npz",
          flush=True)


if __name__ == "__main__":
    main()
