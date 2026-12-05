# Shared fast reference sampler: vectorized checkerboard Metropolis.
# Validated against exact 5x5 enumeration (d1=0.018, d2=0.0098).
import numpy as np


class CheckerboardMCMC:
    """Vectorized checkerboard Metropolis for grid Ising models.

    Runs C independent chains simultaneously; state (C, N) int8.
    Equilibrium distribution identical to long-run Glauber dynamics.
    """

    def __init__(self, model, n_chains: int, rng, shape=None):
        self.model = model
        self.C = n_chains
        self.rng = rng
        self.state = rng.choice([-1, 1], size=(n_chains, model.N)).astype(np.int8)
        if shape is None:
            n = int(round(model.N ** 0.5))
            shape = (n, n)
        r = np.arange(model.N) // shape[1]
        c = np.arange(model.N) % shape[1]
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
        """After burn-in, record ALL chains every `thin` sweeps.
        Samples returned: n_blocks * C. Total sweeps: burn + n_blocks*thin."""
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
