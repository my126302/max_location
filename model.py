"""Max-location sampling and the EM/MoM baselines used in the paper."""

from dataclasses import dataclass

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import minimize, minimize_scalar
from scipy.special import logsumexp
from scipy.stats import cauchy, norm, t

GAUSSIAN = "Gaussian"
STUDENT = "Student-t(5.5)"
BASE_SEED = 20260823
N_VALUES = (1000, 1668, 2783, 4642, 7743, 12915, 21544, 35938, 59948, 100000)
EPSILONS = tuple(round(float(x), 4) for x in np.linspace(0.0, 0.08, 10))
CENTERS = tuple(round(float(x), 4) for x in np.linspace(0.0, 5.0, 10))
EM_MAX_ITER = 1000
EM_LL_TOL = 1e-6
EM_MSTEP_TOL = 1e-5


@dataclass(frozen=True)
class StudentNoise:
    df: float = 5.5

    def cdf(self, x, scale=1.):
        return t.cdf(x, self.df, scale=scale)

    def pdf(self, x, scale=1.):
        return t.pdf(x, self.df, scale=scale)

    def logcdf(self, x, scale=1.):
        return t.logcdf(x, self.df, scale=scale)

    def logpdf(self, x, scale=1.):
        return t.logpdf(x, self.df, scale=scale)


def distribution(noise):
    if noise == GAUSSIAN:
        return norm
    if noise == STUDENT:
        return StudentNoise()
    raise ValueError(f"Unknown noise distribution: {noise}")


def truth(k):
    return np.linspace(-.75, .75, k)


def starts(k):
    return [np.linspace(a, b, k) for a, b in
            ((-.5, .5), (-.25, .25), (-.9, .9), (-.9, .3), (-.3, .9))]


def clean_sample(noise, rep):
    seed = int(np.random.SeedSequence([BASE_SEED, 1 if noise == GAUSSIAN else 2, rep]).generate_state(1)[0])
    rng = np.random.default_rng(seed)
    shape = (5, N_VALUES[-1])
    draws = rng.normal(size=shape) if noise == GAUSSIAN else rng.standard_t(5.5, size=shape)
    return seed, np.max(truth(5)[:, None] + draws, axis=0)


def contamination_seed(panel, epsilon, center, rep):
    eps_code = int(round(float(epsilon) * 10000))
    center_code = int(round(float(center) * 10000))
    return 20260617 + 10_000_000 * (1 if panel == "c" else 2) + 10_000 * eps_code + 10 * center_code + rep


def contaminated_sample(panel, epsilon, center, rep):
    seed = contamination_seed(panel, epsilon, center, rep)
    rng = np.random.RandomState(seed)
    clean = np.max(norm.rvs(loc=0, scale=1.0, size=(3, 10000), random_state=rng) + truth(3)[:, None], axis=0)
    outliers = cauchy.rvs(loc=float(center), scale=1.0, size=10000, random_state=rng)
    mask = rng.random_sample(size=10000) < float(epsilon)
    return seed, np.sort(np.where(mask, outliers, clean))


def max_cdf(x, theta, dist=norm):
    x_theta = np.atleast_1d(x)[None, :] - np.asarray(theta, dtype=float)[:, None]
    return np.prod(dist.cdf(x_theta, scale=1.0), axis=0)


def max_pdf(x, theta, dist=norm):
    x_theta = np.atleast_1d(x)[None, :] - np.asarray(theta, dtype=float)[:, None]
    cdf_vals = np.maximum(dist.cdf(x_theta, scale=1.0), 1e-300)
    score_sum = np.sum(dist.pdf(x_theta, scale=1.0) / cdf_vals, axis=0)
    return score_sum * max_cdf(x, theta, dist)


def observed_loglik(theta, xs, dist):
    u = np.asarray(xs, dtype=float)[:, None] - np.asarray(theta, dtype=float)[None, :]
    logcdf = dist.logcdf(u, scale=1.0)
    logpdf = dist.logpdf(u, scale=1.0)
    return float(np.sum(np.sum(logcdf, axis=1) + logsumexp(logpdf - logcdf, axis=1)))


def em_step(xs, theta, dist, xatol):
    u = np.asarray(xs, dtype=float)[:, None] - np.asarray(theta, dtype=float)[None, :]
    log_rho = np.clip(dist.logpdf(u, scale=1.0) - dist.logcdf(u, scale=1.0), -700, 700)
    weights = np.exp(log_rho - np.max(log_rho, axis=1, keepdims=True))
    tau = weights / np.maximum(np.sum(weights, axis=1, keepdims=True), 1e-300)
    bad = ~np.all(np.isfinite(tau), axis=1)
    if np.any(bad):
        tau[bad, :] = 1.0 / len(theta)

    def objective(a, j):
        u = np.asarray(xs, dtype=float) - float(a)
        tau_j = np.asarray(tau[:, j], dtype=float)
        logpdf, logcdf = dist.logpdf(u, scale=1.0), dist.logcdf(u, scale=1.0)
        return -float(np.sum(tau_j * logpdf + (1.0 - tau_j) * logcdf))

    updated = np.array([
        minimize_scalar(objective, args=(j,), bounds=(-1.0, 1.0), method="bounded",
                        options={"xatol": xatol, "maxiter": 100}).x
        for j in range(len(theta))
    ])
    return np.sort(np.clip(updated, -1.0, 1.0))


@dataclass(frozen=True)
class EMFit:
    theta: np.ndarray
    iterations: int
    converged: bool
    monotone: bool
    loglik: float


def fit_em(xs, k, noise, *, details=False):
    """Use the same observed log-likelihood rule in every panel."""
    dist = distribution(noise)
    theta = np.sort(np.clip(starts(k)[0], -1.0, 1.0))
    previous = observed_loglik(theta, xs, dist)
    converged, monotone = False, True
    for iteration in range(1, EM_MAX_ITER + 1):
        new = em_step(xs, theta, dist, EM_MSTEP_TOL)
        current = observed_loglik(new, xs, dist)
        change = abs(current - previous)
        if current < previous:
            monotone = False
            converged = change <= EM_LL_TOL * (1.0 + abs(previous))
            break
        theta = new
        previous = current
        if change <= EM_LL_TOL * (1.0 + abs(current)):
            converged = True
            break
    return EMFit(theta, iteration, converged, monotone, previous) if details else theta


MOMENT_GRID = np.linspace(-10.0, 10.0, 700)
_NODES, _WEIGHTS = leggauss(700)
T_MOMENT_GRID = np.tan(0.5 * np.pi * _NODES)
T_MOMENT_WEIGHTS = _WEIGHTS * 0.5 * np.pi * (1.0 + T_MOMENT_GRID**2)


def fit_mom(xs, k, noise, archived_t_baseline=False):
    xs = np.asarray(xs, dtype=float)
    orders = range(1, k + 1)
    empirical = np.array([np.mean(xs**j) for j in orders], dtype=float)
    dist = distribution(noise)
    runtime_t = noise == STUDENT and not archived_t_baseline

    def objective(theta):
        if noise == STUDENT:
            # The archived accuracy baseline sorts theta before population integration.
            point = np.sort(np.asarray(theta, dtype=float)) if archived_t_baseline else theta
            density = max_pdf(T_MOMENT_GRID, point, dist)
            residual = np.array([np.sum(T_MOMENT_WEIGHTS * T_MOMENT_GRID**j * density)
                                 for j in orders], dtype=float) - empirical
        else:
            density = max_pdf(MOMENT_GRID, theta, dist)
            residual = np.array([np.trapz((MOMENT_GRID**j) * density, MOMENT_GRID)
                                 for j in orders]) - empirical
        return float(np.sum(residual**2) if runtime_t else residual @ residual)

    options = ({"maxiter": 150, "ftol": 1e-10, "gtol": 1e-7} if runtime_t
               else {"maxiter": 100, "ftol": 1e-8, "gtol": 1e-6})
    best, best_value = None, np.inf
    for start in starts(k):
        result = minimize(objective, start, method="L-BFGS-B", bounds=[(-1, 1)]*k, options=options)
        if result.fun < best_value:
            best, best_value = result.x, result.fun
    if best is None:
        raise RuntimeError("MoM produced no finite solution")
    return np.sort(best)
