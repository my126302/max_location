"""The adaptive GML of Figures 1--2 and fixed-five GML of Figure 3."""

from dataclasses import dataclass
from itertools import product

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import brentq, minimize
from scipy.special import gammaln, log_ndtr, stdtr
from scipy.stats import laplace, norm

from model import GAUSSIAN, distribution, max_cdf, starts


def candidate(mu, sigma, tail=None, cut=0.0, precision=2):
    suffix = "" if tail is None else f"+{tail}"
    name = f"norm{suffix}(mu={mu:.{precision}f}, sigma={sigma:.{precision}f}"
    name += ")" if tail is None else f", lmd={cut:.2f})"

    def g(x):
        density = norm.pdf(x, loc=mu, scale=sigma)
        if tail is None:
            return density
        if tail == "const":
            return np.where(x <= cut, density, norm.pdf(cut, loc=mu, scale=sigma))
        scale = norm.pdf(cut, loc=mu, scale=sigma) / laplace.pdf(cut, loc=mu, scale=1)
        return np.where(x <= cut, density, scale * laplace.pdf(x, loc=mu, scale=1))

    def gp(x):
        derivative = -(x - mu) / sigma**2 * norm.pdf(x, loc=mu, scale=sigma)
        if tail is None:
            return derivative
        if tail == "const":
            return np.where(x <= cut, derivative, 0.0)
        scale = norm.pdf(cut, loc=mu, scale=sigma) / laplace.pdf(cut, loc=mu, scale=1)
        lp = -np.sign(x - mu) * laplace.pdf(x, loc=mu, scale=1)
        return np.where(x <= cut, derivative, scale * lp)

    return g, gp, name


def pools():
    centers = np.linspace(-1, 2, 15)
    sigmas = np.linspace(0.2, 1, 8)
    cuts = np.linspace(-2, 2, 15)
    five = [candidate(mu, sigma) for mu, sigma in product(centers, sigmas)]
    for tail in ("const", "exp"):
        five.extend(candidate(mu, sigma, tail) for mu, sigma in product(centers, sigmas))
        five.extend(candidate(mu, 1/3, tail, cut) for mu, cut in product(centers, cuts))
    seven = [candidate(mu, .63, precision=3) for mu in centers]
    nine = [candidate(mu, .63, precision=3) for mu in np.r_[centers[[0,1,2,3,4,5,12,13,14]], 1.995]]
    return {5: five, 7: seven, 9: nine}


PRELIMINARY = (
    "norm(mu=-1.00, sigma=0.20)",
    "norm(mu=1.36, sigma=0.20)",
    "norm+const(mu=2.00, sigma=0.33, lmd=0.29)",
    "norm+const(mu=0.29, sigma=0.20, lmd=0.00)",
    "norm+const(mu=2.00, sigma=0.33, lmd=0.57)",
    "norm+const(mu=2.00, sigma=0.33, lmd=-0.29)",
    "norm+const(mu=-0.79, sigma=0.33, lmd=-0.57)",
    "norm(mu=0.93, sigma=0.20)",
    "norm(mu=-0.14, sigma=0.20)",
    "norm+const(mu=1.57, sigma=0.33, lmd=-0.86)",
)


@dataclass(frozen=True)
class Controls:
    select_shrink: float
    final_shrink: float
    final_ridge: float
    standardize: bool = False
    variance_floor: float = 0.0
    pseudoinverse: bool = False


CONTROLS = {
    5: Controls(.10, .10, 1e-6, pseudoinverse=True),
    7: Controls(0.0, .10, 0.0, standardize=True, variance_floor=1e-12),
    9: Controls(.10, .05, 0.0, standardize=True),
}


def regularized(matrix, ridge, shrink):
    matrix = 0.5 * (np.asarray(matrix, dtype=float) + np.asarray(matrix, dtype=float).T)
    if shrink:
        matrix = (1.0 - shrink) * matrix + shrink * np.diag(np.diag(matrix))
    scale = float(np.trace(matrix)) / max(len(matrix), 1)
    return matrix + ridge * scale * np.eye(len(matrix))


def information(g, covariance, shrink):
    info = g.T @ np.linalg.pinv(regularized(covariance, 1e-4, shrink)) @ g
    score = float(np.trace(np.linalg.pinv(info)))
    rank = int(np.linalg.matrix_rank(g, tol=1e-14))
    eigenvalues = np.linalg.eigvalsh(0.5 * (info + info.T))
    positive = eigenvalues[eigenvalues > 1e-12]
    condition = np.inf if len(positive) < info.shape[0] else float(positive[-1] / positive[0])
    return score, condition, rank


class AdaptiveGML:
    def __init__(self, noise, k):
        self.dist = distribution(noise)
        self.grid = np.linspace(-12., 12., 1000) if noise == GAUSSIAN else np.linspace(-30., 30., 1200)
        self.du = float(self.grid[1] - self.grid[0])
        self.starts, self.bounds = starts(k), [(-1., 1.)]*k
        self.pools = pools()
        lookup = {row[2]: row for row in self.pools[5]}
        self.preliminary = self.tabulate([lookup[name] for name in PRELIMINARY])
        self.arrays = {m: self.tabulate(rows) for m, rows in self.pools.items()}

    def tabulate(self, rows):
        return ([g for g, _, _ in rows], np.array([g(self.grid) for g, _, _ in rows]),
                np.array([gp(self.grid) for _, gp, _ in rows]))

    def reverse_hazard(self, theta):
        z = self.grid[:, None] - np.asarray(theta, dtype=float)[None, :]
        return self.dist.pdf(z, scale=1.0) / np.maximum(self.dist.cdf(z, scale=1.0), 1e-300)

    def covariance(self, theta, derivatives):
        f = np.maximum(max_cdf(self.grid, theta, self.dist), 1e-200)
        u, v = f[:, None], f[None, :]
        kernel = (np.minimum(u, v) - u * v) / (u * v + 1e-200)
        return self.du**2 * derivatives @ kernel @ derivatives.T

    def optimize(self, values, derivatives, empirical, weight, initial):
        def residual(theta):
            return empirical - (self.du * (values @ self.reverse_hazard(theta))).sum(axis=1)

        def objective(theta):
            r = residual(theta)
            return float(r @ r if weight is None else r @ weight @ r)

        def gradient(theta):
            r = residual(theta)
            g = self.du * (derivatives @ self.reverse_hazard(theta))
            return -2.0 * g.T @ (r if weight is None else weight @ r)

        best = None
        for point in initial:
            result = minimize(objective, np.clip(np.asarray(point, dtype=float), -1.0, 1.0),
                              jac=gradient, method="L-BFGS-B", bounds=self.bounds,
                              options={"maxiter": 50, "ftol": 1e-6, "gtol": 1e-5})
            if np.isfinite(result.fun) and (best is None or result.fun < best.fun):
                best = result
        if best is None:
            raise RuntimeError("GML produced no finite solution")
        return np.sort(np.asarray(best.x, dtype=float)), bool(best.success)

    def two_step(self, xs, functions, values, derivatives, cfg):
        xs = np.sort(xs)
        weights = 1 / (1 + np.arange(len(xs)))
        empirical = np.array([np.sum(g(np.sort(xs)) * weights) for g in functions])
        initial, ok1 = self.optimize(values, derivatives, empirical, None, self.starts)
        covariance = regularized(self.covariance(initial, derivatives), cfg.final_ridge, cfg.final_shrink)
        weight = np.linalg.pinv(covariance) if cfg.pseudoinverse else np.linalg.inv(covariance)
        theta, ok2 = self.optimize(values, derivatives, empirical, weight, [initial])
        return theta, ok1 and ok2

    def select(self, derivatives, reference, m, cfg):
        g = self.du * (derivatives @ self.reverse_hazard(reference))
        covariance = self.covariance(reference, derivatives)
        covariance = 0.5 * (covariance + covariance.T)
        scales = np.ones(len(g), dtype=float)
        remaining = list(range(len(g)))
        if cfg.standardize:
            variance = np.diag(covariance)
            positive = variance[np.isfinite(variance) & (variance > 0)]
            if not len(positive):
                raise RuntimeError("No candidates with positive variance")
            eligible = np.isfinite(variance) & (variance > cfg.variance_floor * np.median(positive))
            remaining = np.flatnonzero(eligible).tolist()
            scales[eligible] = np.sqrt(variance[eligible])
            g = g / scales[:, None]
            covariance = covariance / np.outer(scales, scales)
            covariance = 0.5 * (covariance + covariance.T)

        selected = []
        for _ in range(m):
            best, best_score = None, np.inf
            for index in remaining:
                trial = selected + [index]
                score, _, rank = information(g[trial], covariance[np.ix_(trial, trial)], cfg.select_shrink)
                # The frozen selector used the five-component rank penalty in all panels.
                if len(trial) >= 5 and rank < 5:
                    score += 1e12 * (5 - rank)
                if np.isfinite(score) and score < best_score:
                    best, best_score = index, score
            if best is None:
                raise RuntimeError(f"No finite candidate for m={m}")
            selected.append(best)
            remaining.remove(best)
        information(g[selected], covariance[np.ix_(selected, selected)], cfg.select_shrink)
        return selected, scales[selected]

    def fit(self, xs, m, theta5=None):
        cfg = CONTROLS[m]
        if m == 5:
            reference, _ = self.two_step(xs, *self.preliminary, cfg)
        else:
            reference = self.fit(xs, 5)[0] if theta5 is None else theta5
        functions, values, derivatives = self.arrays[m]
        indices, scales = self.select(derivatives, reference, m, cfg)
        functions = [lambda x, g=functions[i], s=s: g(x)/s for i, s in zip(indices, scales)]
        theta, ok = self.two_step(xs, functions, values[indices]/scales[:, None],
                                  derivatives[indices]/scales[:, None], cfg)
        return theta, ok


class FixedFiveGML:
    def __init__(self, noise, sigma):
        self.noise, self.sigma, self.h = noise, sigma, .15 * sigma
        self.starts = starts(5)
        reference = np.linspace(-.9, .9, 5)
        width = 12 if noise == GAUSSIAN else 20
        self.centers = np.array([
            brentq(lambda x: self.logcdf((x-reference)/sigma).sum()-np.log(p),
                   -1-width*sigma, 1+width*sigma, xtol=1e-13)
            for p in (.1, .3, .5, .7, .9)
        ])
        z, w = leggauss(32)
        u = (z+1)/2
        self.x = self.centers[:, None]+self.h*z[None, :]
        self.weights = 3*w*u*(1-u)
        edges = np.sort(np.r_[self.centers-self.h, self.centers+self.h])
        half = np.diff(edges)/2
        self.cov_x = ((edges[:-1]+edges[1:])[:, None]/2+half[:, None]*z).ravel()
        self.cov_weights = (half[:, None]*w).ravel()
        self.cov_g = self.values(self.cov_x)
        self.upper = edges[-1]

    def logcdf(self, z):
        return log_ndtr(z) if self.noise == GAUSSIAN else np.log(stdtr(5.5, z))

    def logpdf(self, z):
        if self.noise == GAUSSIAN:
            return norm.logpdf(z)
        df = 5.5
        const = gammaln((df+1)/2)-gammaln(df/2)-.5*np.log(df*np.pi)
        return const-(df+1)/2*np.log1p(np.square(z)/df)

    def values(self, x):
        u = np.clip((np.asarray(x)[None, :]-self.centers[:, None]+self.h)/(2*self.h), 0, 1)
        return u*u*(3-2*u)

    def moments_jacobian(self, theta):
        z = (self.x[:, :, None]-np.asarray(theta)[None, None, :])/self.sigma
        lc = self.logcdf(z)
        moments = -(lc.sum(axis=2)@self.weights)
        rate = np.exp(self.logpdf(z)-lc)/self.sigma
        return moments, np.einsum("mqk,q->mk", rate, self.weights)

    def covariance(self, theta):
        z = (self.cov_x[:, None]-np.asarray(theta)[None, :])/self.sigma
        lc = self.logcdf(z)
        log_fmax = lc.sum(axis=1)
        rate = np.exp(self.logpdf(z)-lc).sum(axis=1)/self.sigma
        weighted = self.cov_weights*rate*np.exp(-log_fmax)
        # Above the last transition all five functions equal one.
        tail = np.expm1(-self.logcdf((self.upper-np.asarray(theta))/self.sigma).sum())
        return (self.cov_g*weighted)@self.cov_g.T+tail

    def fit(self, xs):
        empirical = self.values(xs)@(1/np.arange(1, len(xs)+1))
        n = len(xs)

        def optimize(initial, weight):
            def objective(theta):
                values, jacobian = self.moments_jacobian(theta)
                r = values-empirical
                return n*(r@weight@r), 2*n*(jacobian.T@weight@r)

            best = None
            for point in initial:
                result = minimize(objective, point, jac=True, method="L-BFGS-B", bounds=[(-1,1)]*5,
                                  options={"maxiter":1000,"ftol":1e-12,"gtol":1e-7,"maxls":50})
                if best is None or result.fun < best.fun:
                    best = result
            return best

        first = optimize(self.starts, np.eye(5))
        cov = self.covariance(first.x)
        cov = .9*cov+.1*np.diag(np.diag(cov))+1e-6*np.trace(cov)/5*np.eye(5)
        weight = np.linalg.inv(cov)
        weight = weight/(np.trace(weight)/5)
        second = optimize([first.x], weight)
        return np.sort(second.x), bool(second.success)
