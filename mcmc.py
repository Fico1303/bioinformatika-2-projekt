"""Metropolis sampler and convergence diagnostics, implemented from scratch.

No MCMC libraries are used: only numpy (and scipy's gaussian_kde for the target).
States are 2D points x = (log10 L, e).
"""
import numpy as np
from scipy.stats import gaussian_kde


# ---------------------------------------------------------------------------
# Target density
# ---------------------------------------------------------------------------

class ExactLogTarget:
    """log pi(x) evaluated directly with the KDE (slow, used as a reference)."""

    def __init__(self, kde, e_bounds=(0.0, 1.0)):
        self.kde = kde
        self.e_lo, self.e_hi = e_bounds

    def __call__(self, pts):
        pts = np.atleast_2d(np.asarray(pts, float))
        out = np.full(len(pts), -np.inf)
        ok = (pts[:, 1] >= self.e_lo) & (pts[:, 1] <= self.e_hi)
        if ok.any():
            out[ok] = self.kde.logpdf(pts[ok].T)
        return out


class GridLogTarget:
    """log pi(x) precomputed on a regular grid and bilinearly interpolated.

    Points outside the grid, or with e outside [0, 1], get log pi = -inf,
    so proposals there are always rejected.
    """

    def __init__(self, xg, yg, logp, e_bounds=(0.0, 1.0)):
        self.xg, self.yg = np.asarray(xg, float), np.asarray(yg, float)
        self.logp = np.asarray(logp, float)  # shape (len(xg), len(yg))
        self.dx = self.xg[1] - self.xg[0]
        self.dy = self.yg[1] - self.yg[0]
        self.nx, self.ny = len(self.xg), len(self.yg)
        self.e_lo, self.e_hi = e_bounds

    @classmethod
    def from_kde(cls, kde, x_range, y_range, n=(300, 300), e_bounds=(0.0, 1.0)):
        xg = np.linspace(*x_range, n[0])
        yg = np.linspace(*y_range, n[1])
        X, Y = np.meshgrid(xg, yg, indexing="ij")
        logp = kde.logpdf(np.vstack([X.ravel(), Y.ravel()])).reshape(X.shape)
        return cls(xg, yg, logp, e_bounds)

    def __call__(self, pts):
        pts = np.asarray(pts, float)
        x, y = pts[..., 0], pts[..., 1]
        fx = (x - self.xg[0]) / self.dx
        fy = (y - self.yg[0]) / self.dy
        inside = ((fx >= 0) & (fx <= self.nx - 1) & (fy >= 0) & (fy <= self.ny - 1)
                  & (y >= self.e_lo) & (y <= self.e_hi))
        i = np.clip(np.floor(np.nan_to_num(fx)).astype(int), 0, self.nx - 2)
        j = np.clip(np.floor(np.nan_to_num(fy)).astype(int), 0, self.ny - 2)
        tx, ty = fx - i, fy - j
        L = self.logp
        v = ((1 - tx) * (1 - ty) * L[i, j] + tx * (1 - ty) * L[i + 1, j]
             + (1 - tx) * ty * L[i, j + 1] + tx * ty * L[i + 1, j + 1])
        return np.where(inside, v, -np.inf)

    def in_support(self, pts):
        return np.isfinite(self(pts))


def fit_kde(data, bw=None, subsample=None, seed=0):
    """data: shape (2, n). Optionally fit on a random subsample."""
    if subsample is not None and data.shape[1] > subsample:
        rng = np.random.default_rng(seed)
        data = data[:, rng.choice(data.shape[1], subsample, replace=False)]
    return gaussian_kde(data, bw_method=bw)


def kde_reference_sample(kde, n, target, seed=1):
    """Direct (i.i.d.) sample from the KDE, truncated to the target's support
    (e in [0, 1] and inside the grid) by rejection, so it matches what the
    Metropolis sampler targets."""
    rng = np.random.default_rng(seed)
    out, total = [], 0
    while total < n:
        s = kde.resample(2 * n, seed=rng).T
        s = s[target.in_support(s)]
        out.append(s)
        total += len(s)
    return np.vstack(out)[:n]


# ---------------------------------------------------------------------------
# Metropolis algorithm
# ---------------------------------------------------------------------------

def metropolis(log_target, x0, sigma, n_iter, seed=None):
    """Random-walk Metropolis with Gaussian proposal N(0, diag(sigma^2)).

    Runs m chains in parallel (vectorised over chains).

    x0     : (m, d) starting points
    sigma  : (d,) step sizes, or (m, d) to give every chain its own step sizes
    returns: samples (m, n_iter + 1, d) including the start, accepted (m, n_iter)
    """
    rng = np.random.default_rng(seed)
    x = np.array(x0, float, ndmin=2)
    m, d = x.shape
    sigma = np.broadcast_to(np.asarray(sigma, float), (m, d))
    lp = log_target(x)

    samples = np.empty((m, n_iter + 1, d))
    samples[:, 0] = x
    accepted = np.zeros((m, n_iter), dtype=bool)

    for t in range(n_iter):
        prop = x + sigma * rng.standard_normal((m, d))   # symmetric proposal
        lp_prop = log_target(prop)                        # -inf outside support
        # accept with prob min(1, pi(x')/pi(x)), in log space
        with np.errstate(invalid="ignore"):
            acc = np.log(rng.uniform(size=m)) < lp_prop - lp
        x = np.where(acc[:, None], prop, x)
        lp = np.where(acc, lp_prop, lp)
        samples[:, t + 1] = x
        accepted[:, t] = acc
    return samples, accepted


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------

def autocorr(x, max_lag=None):
    """Autocorrelation function of a 1D series, computed via FFT."""
    x = np.asarray(x, float)
    n = len(x)
    x = x - x.mean()
    nfft = 1 << (2 * n - 1).bit_length()
    f = np.fft.rfft(x, nfft)
    acov = np.fft.irfft(f * np.conj(f), nfft)[:n] / n
    if acov[0] <= 0:                     # constant chain (never moved)
        rho = np.zeros(n)
        rho[0] = 1.0
    else:
        rho = acov / acov[0]
    return rho if max_lag is None else rho[:max_lag + 1]


def ess_1d(x):
    """Effective sample size of one chain (Geyer's initial monotone sequence).

    tau = -1 + 2 * sum_k Gamma_k,  Gamma_k = rho_{2k} + rho_{2k+1},
    truncated at the first non-positive Gamma_k and forced to be monotone.
    ESS = n / tau.
    """
    x = np.asarray(x, float)
    n = len(x)
    if np.ptp(x) == 0:
        return 1.0
    rho = autocorr(x)
    k = (n - 1) // 2
    gamma = rho[0:2 * k:2] + rho[1:2 * k:2]
    nonpos = np.flatnonzero(gamma <= 0)
    if len(nonpos):
        gamma = gamma[:nonpos[0]]
    gamma = np.minimum.accumulate(gamma)
    tau = max(-1.0 + 2.0 * gamma.sum(), 1.0 / np.log10(n))
    return n / tau


def ess(chains):
    """Total ESS over m chains: chains has shape (m, n). Sum of per-chain ESS."""
    return float(sum(ess_1d(c) for c in np.atleast_2d(chains)))


def gelman_rubin(chains):
    """chains: (m, n), m chains of length n, after burn-in."""
    m, n = chains.shape
    chain_means = chains.mean(axis=1)
    B = n * chain_means.var(ddof=1)            # between-chain variance
    W = chains.var(axis=1, ddof=1).mean()      # within-chain variance
    V = (n - 1) / n * W + B / n                # pooled variance estimate
    return float(np.sqrt(V / W)) if W > 0 else np.inf


def split_gelman_rubin(chains):
    """Splits each chain in half, which also detects chains that are still drifting."""
    m, n = chains.shape
    half = n // 2
    return gelman_rubin(chains[:, :2 * half].reshape(2 * m, half))


def running_rhat(samples, dim, checkpoints):
    """Split-R-hat on the first t iterations (discarding the first half as burn-in),
    for each t in checkpoints. samples: (m, n, d)."""
    out = []
    for t in checkpoints:
        out.append(split_gelman_rubin(samples[:, t // 2:t, dim]))
    return np.array(out)


# ---------------------------------------------------------------------------
# Comparison helpers
# ---------------------------------------------------------------------------

def hist2d_density(pts, xedges, yedges):
    """Normalised 2D histogram (probabilities summing to 1 over the bins)."""
    H, _, _ = np.histogram2d(pts[:, 0], pts[:, 1], bins=[xedges, yedges])
    return H / H.sum()


def total_variation(p, q):
    """Total variation distance between two binned distributions, in [0, 1]."""
    return 0.5 * np.abs(p - q).sum()
