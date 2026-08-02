import os, sys, time, json, pickle
import numpy as np

sys.path.insert(0, '/home/claude/SamplingDecisions')
from decisionflow import (IsingModel, ProductPrior, LocalBoltzmannPrior,
                           alg1_sample, mh_sample, metrics)


class MCMCReference:
    """Approximate (mag, corr) reference from a long MCMC run.
    Used in place of Enumeration/ExactReference when N is too large for
    either (N > 26): here N=100 (10x10) and N=400 (20x20)."""
    def __init__(self, model, n_samples=20000, burn_in=20000, thin=50, seed=999):
        t0 = time.time()
        samples = mh_sample(model, n_samples, np.random.default_rng(seed),
                             burn_in=burn_in, thin=thin)
        self.mag, self.corr = metrics.sample_moments(samples)
        self.samples = samples
        self.build_time = time.time() - t0


def abs_delta1(mag, mag_ref):
    return float(np.mean(np.abs(mag - mag_ref)))


def abs_delta2_edges(model, corr, corr_ref):
    ei, ej = model.ei, model.ej
    return float(np.mean(np.abs(corr[ei, ej] - corr_ref[ei, ej])))


def delta2_edges(model, corr, corr_ref):
    """Relative pairwise mismatch restricted to graph edges (avoids the
    blow-up of the global delta2 when many far-apart pairs have a true
    correlation near zero, which happens for large lattices)."""
    ei, ej = model.ei, model.ej
    num = np.abs(corr[ei, ej] - corr_ref[ei, ej])
    den = np.abs(corr_ref[ei, ej]) + 1e-12
    return float(np.mean(num / den))


def ess_of_weights(log_w):
    lw = log_w - log_w.max()
    w = np.exp(lw)
    return float(w.sum()**2 / (w**2).sum())


def run_size(n, m, K_values, seed=42, mcmc_kwargs=None, verbose=True,
             model_kwargs=None, model=None, ref=None, do_mcmc_direct=True):
    model_kwargs = model_kwargs or {}
    mcmc_kwargs = mcmc_kwargs or {}
    if model is None:
        model = IsingModel.grid(n, m, seed=seed, **model_kwargs)
    N = model.N
    if verbose:
        print(f"\n=== Ising {n}x{m}  N={N}  edges={len(model.ew)} ===", flush=True)

    if ref is None:
        ref = MCMCReference(model, seed=999, **mcmc_kwargs)
        if verbose:
            print(f"MCMC reference built in {ref.build_time:.1f}s "
                  f"(n_samples={mcmc_kwargs.get('n_samples',20000)}, "
                  f"burn_in={mcmc_kwargs.get('burn_in',20000)}, thin={mcmc_kwargs.get('thin',50)})",
                  flush=True)
    elif verbose:
        print("using cached MCMC reference", flush=True)

    t0 = time.time()
    q_bp = ProductPrior.from_bp(model).q
    t_bp = time.time() - t0
    if verbose:
        print(f"BP marginals computed in {t_bp:.1f}s", flush=True)

    order = list(range(N))
    priors_factory = {
        "Uniform": lambda: ProductPrior.uniform(model),
        "MF": lambda: ProductPrior.from_mean_field(model),
        "BP": lambda: ProductPrior(model, q_bp),
        "LBP": lambda: LocalBoltzmannPrior(model, order=order),
    }

    results = {}
    for K in K_values:
        for name, factory in priors_factory.items():
            rng = np.random.default_rng(K * 1000 + hash(name) % 997)
            prior = factory()
            t0 = time.time()
            paths, log_w = prior.sample(K, rng)
            ess = ess_of_weights(log_w)
            ord_arg = prior.order if prior.requires_fixed_order else None
            S = K
            samples, info = alg1_sample(paths, log_w, S, rng, order=ord_arg,
                                         chunk=min(1000, S),
                                         on_starvation="local_gibbs", model=model,
                                         aggregate="auto")
            dt = time.time() - t0
            vals = metrics.evaluate(samples, model, ref)
            mag_s, corr_s = metrics.sample_moments(samples)
            vals["delta2_edges"] = delta2_edges(model, corr_s, ref.corr)
            vals["abs_d1"] = abs_delta1(mag_s, ref.mag)
            vals["abs_d2_edge"] = abs_delta2_edges(model, corr_s, ref.corr)
            vals.update(starved=info["n_starved"], n_unique=info["n_unique"],
                        ess_frac=ess / K, time=dt)
            results[(name, K)] = vals
            if verbose:
                print(f"  K={K:>6}  {name:<8} |d1|={vals['abs_d1']:.4f} "
                      f"|d2_edge|={vals['abs_d2_edge']:.4f} kl={vals['kl']:.3f} "
                      f"npll={vals['npll']:.3f} ess/K={vals['ess_frac']:.3f} "
                      f"starved={vals['starved']} t={dt:.1f}s", flush=True)

    # MCMC-direct comparison at S = max(K_values), for context
    if do_mcmc_direct:
        S_ref = max(K_values)
        t0 = time.time()
        mc_samples = mh_sample(model, S_ref, np.random.default_rng(12345),
                                burn_in=2000, thin=10)
        vals = metrics.evaluate(mc_samples, model, ref)
        mag_s, corr_s = metrics.sample_moments(mc_samples)
        vals["delta2_edges"] = delta2_edges(model, corr_s, ref.corr)
        vals["abs_d1"] = abs_delta1(mag_s, ref.mag)
        vals["abs_d2_edge"] = abs_delta2_edges(model, corr_s, ref.corr)
        vals.update(time=time.time() - t0)
        results[("MCMC-direct", S_ref)] = vals
        if verbose:
            print(f"  S={S_ref:>6}  {'MCMC':<8} |d1|={vals['abs_d1']:.4f} "
                  f"|d2_edge|={vals['abs_d2_edge']:.4f} kl={vals['kl']:.3f} "
                  f"npll={vals['npll']:.3f} t={vals['time']:.1f}s", flush=True)

    return model, ref, results


def build_and_cache_reference(n, m, seed, model_kwargs, mcmc_kwargs, out_path):
    model = IsingModel.grid(n, m, seed=seed, **(model_kwargs or {}))
    ref = MCMCReference(model, seed=999, **(mcmc_kwargs or {}))
    with open(out_path, "wb") as f:
        pickle.dump({"model": model, "ref": ref}, f)
    print(f"cached model+ref -> {out_path}  (build_time={ref.build_time:.1f}s)")
    return model, ref


if __name__ == "__main__":
    size = sys.argv[1] if len(sys.argv) > 1 else "10x10"
    n, m = map(int, size.split("x"))
    K_values = [2000, 5000, 20000, 50000] if n * m <= 100 else [2000, 5000]
    model, ref, results = run_size(n, m, K_values)
