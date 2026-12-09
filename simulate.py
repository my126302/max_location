"""Run only the simulations used in Figures 1--3, or check frozen seed cases."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
from multiprocessing import get_context
import os
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import pandas as pd
from scipy.stats import t

from figures import KEYS, METHODS, OUTPUT, ROOT, RUNS, read
from gml import AdaptiveGML, FixedFiveGML
from model import (
    CENTERS, EM_LL_TOL, EM_MAX_ITER, EM_MSTEP_TOL, EPSILONS, GAUSSIAN, N_VALUES, STUDENT,
    clean_sample, contaminated_sample, fit_em, fit_mom, truth,
)

LAWS = {"a": GAUSSIAN, "b": STUDENT}
SIGMAS = (.2, .3, .4, .5, .65, .8, 1., 1.5, 2., 3., 5.)
SCALE_SIZES = (1000, 10000, 100000)
FIXED = "GML fixed five"
CONTAMINATION_REPS = 50


@lru_cache(maxsize=3)
def gml(noise, k):
    return AdaptiveGML(noise, k)


def record(figure, panel, n, x, method, rep, seed, theta, *, seconds=None, fingerprint=None, square_rmse=False):
    loss = float(np.mean((theta - truth(len(theta))) ** 2))
    if square_rmse:
        loss = float(np.sqrt(loss))**2
    return dict(figure=figure, panel=panel, n=n, x=x, method=method, rep=rep, seed=seed, loss=loss,
                seconds=seconds, sample_sha256=fingerprint, theta_hat=";".join(format(v, ".17g") for v in theta))


def clean_run(job):
    panel, rep, sizes = job
    noise = LAWS[panel]
    seed, sample = clean_sample(noise, rep)
    model = gml(noise, 5)
    rows = []
    for n in sizes:
        xs = np.sort(sample[:n])
        theta5 = model.fit(xs, 5)[0]
        estimates = [theta5, *(model.fit(xs, m, theta5)[0] for m in (7, 9)), fit_em(xs, 5, noise)]
        rows.extend(record(1, panel, n, n, method, rep, seed, theta)
                    for method, theta in zip(METHODS, estimates))
    return rows


def gaussian_mom(job):
    rep, sizes = job
    seed, sample = clean_sample(GAUSSIAN, rep)
    return [record(1, "a", n, n, "MoM", rep, seed, fit_mom(np.sort(sample[:n]), 5, GAUSSIAN))
            for n in sizes]


def student_mom(sizes=N_VALUES, reps=range(30)):
    # Replay the original accuracy baseline's single (k, n, rep) RNG stream.
    rng = np.random.RandomState(20260611)
    rows = []
    for k in (3, 5):
        for n in N_VALUES:
            for rep in range(30):
                draws = t.rvs(5.5, loc=0, scale=1.0, size=(k,n), random_state=rng)
                if k == 5 and n in sizes and rep in reps:
                    xs = np.sort(np.max(draws + truth(k)[:, None], axis=0))
                    theta = fit_mom(xs, k, STUDENT, archived_t_baseline=True)
                    rows.append(record(1, "b", n, n, "MoM", rep, None, theta, square_rmse=True))
            if k == 5 and n == max(sizes):
                break
    return rows


def cauchy_input(job):
    panel, x, rep = job
    epsilon, center = (x, 1.) if panel == "c" else (.02, x)
    seed, xs = contaminated_sample(panel, epsilon, center, rep)
    fingerprint = hashlib.sha256(xs.astype(np.float64).tobytes()).hexdigest()
    return seed, xs, fingerprint


def cauchy_em_record(job, seed, xs, fingerprint):
    panel, x, rep = job
    fit = fit_em(xs, 3, GAUSSIAN, details=True)
    row = record(1, panel, len(xs), x, "EM/MLE", rep, seed, fit.theta,
                 fingerprint=fingerprint, square_rmse=True)
    return dict(row, em_max_iter=EM_MAX_ITER, em_ll_tol=EM_LL_TOL, em_mstep_tol=EM_MSTEP_TOL,
                em_iterations=fit.iterations, em_converged=fit.converged,
                em_monotone=fit.monotone, em_loglik=fit.loglik)


def cauchy_jobs():
    return [(panel, x, rep) for panel, grid in (("c", EPSILONS), ("d", CENTERS))
            for x in grid for rep in range(CONTAMINATION_REPS)]


def cauchy_run(job):
    panel, x, rep = job
    seed, xs, fingerprint = cauchy_input(job)
    model = gml(GAUSSIAN, 3)
    theta5 = model.fit(xs, 5)[0]
    estimates = [theta5, *(model.fit(xs, m, theta5)[0] for m in (7, 9))]
    rows = [record(1, panel, len(xs), x, method, rep, seed, theta, fingerprint=fingerprint)
            for method, theta in zip(METHODS[:3], estimates)]
    rows.append(cauchy_em_record(job, seed, xs, fingerprint))
    rows.append(record(1, panel, len(xs), x, "MoM", rep, seed, fit_mom(xs, 3, GAUSSIAN),
                       fingerprint=fingerprint, square_rmse=True))
    return rows


def runtime_run(job):
    panel, rep, sizes = job
    noise = LAWS[panel]
    model = gml(noise, 5)
    seed, sample = clean_sample(noise, rep)
    rows = []
    for i, n in enumerate(sizes):
        xs = np.sort(sample[:n])
        shift = (rep + i) % len(METHODS)
        for method in METHODS[shift:] + METHODS[:shift]:
            start = time.perf_counter()
            if method == "EM/MLE":
                theta = fit_em(xs, 5, noise)
            elif method == "MoM":
                theta = fit_mom(xs, 5, noise)
            else:
                theta = model.fit(xs, int(method[-1]))[0]
            seconds = time.perf_counter() - start
            rows.append(record(2, panel, n, n, method, rep, seed, theta, seconds=seconds))
    return rows


def scale_run(job):
    panel, sigma, rep, sizes = job
    noise = LAWS[panel]
    model = FixedFiveGML(noise, sigma)
    seed = int(np.random.SeedSequence([20261114, 5, rep]).generate_state(1)[0])
    rng = np.random.default_rng(seed)
    shape = (5, 100000)
    draws = rng.normal(size=shape) if noise == GAUSSIAN else rng.standard_t(5.5, size=shape)
    sample = (truth(5)[:, None] + sigma*draws).max(axis=0)
    rows = []
    for n in sizes:
        xs = np.sort(sample[:n])
        theta, _ = model.fit(xs)
        fingerprint = hashlib.sha256(xs.astype("<f8").tobytes()).hexdigest()
        rows.append(record(3, panel, n, sigma, FIXED, rep, seed, theta, fingerprint=fingerprint))
    return rows


def batch(fn, jobs, workers):
    if workers == 1:
        return [row for job in jobs for row in fn(job)]
    rows = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as executor:
        for i, block in enumerate(executor.map(fn, jobs), 1):
            rows.extend(block)
            if i % 50 == 0 or i == len(jobs):
                print(f"{fn.__name__}: {i}/{len(jobs)}", flush=True)
    return rows


def simulate(stage, workers):
    if stage == "accuracy":
        return (batch(clean_run, [(panel, rep, N_VALUES) for panel in LAWS for rep in range(400,450)], workers)
                + batch(gaussian_mom, [(rep, N_VALUES) for rep in range(50)], workers)
                + student_mom()
                + batch(cauchy_run, cauchy_jobs(), workers))
    if stage == "runtime":
        return batch(runtime_run, [(panel, rep, N_VALUES) for panel in LAWS for rep in range(500,510)], 1)
    return batch(scale_run, [(panel, sigma, rep, SCALE_SIZES) for panel in LAWS
                            for sigma in SIGMAS for rep in range(900,950)], workers)


def smoke(out):
    ns = (1000,)
    rows = []
    for panel in LAWS:
        rows.extend(clean_run((panel, 400, ns)))
        rows.extend(runtime_run((panel, 500, ns)))
        rows.extend(scale_run((panel, .65, 900, ns)))
    rows.extend(gaussian_mom((0, ns)))
    rows.extend(student_mom(ns, range(1)))
    rows.extend(cauchy_run(("c", .08, 0)))
    rows.extend(cauchy_run(("d", 5., 0)))

    actual = pd.DataFrame(rows)
    joined = actual.merge(read(RUNS), on=[*KEYS, "rep"], validate="one_to_one", suffixes=("", "_archived"))
    if len(joined) != len(actual):
        raise ValueError("A seed check has no frozen result")
    np.testing.assert_allclose(joined.loss, joined.loss_archived, rtol=1e-12, atol=2e-14)
    seeds = joined.seed_archived.notna()
    hashes = joined.sample_sha256_archived.notna()
    np.testing.assert_array_equal(joined.seed[seeds], joined.seed_archived[seeds])
    np.testing.assert_array_equal(joined.sample_sha256[hashes], joined.sample_sha256_archived[hashes])
    joined["absolute_difference"] = abs(joined.loss - joined.loss_archived)
    joined[[*KEYS, "rep", "loss", "loss_archived", "absolute_difference"]].to_csv(out/"seed_check.csv", index=False)
    print(f"{len(joined)} seed checks; maximum squared-error difference: {joined.absolute_difference.max():.3g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("accuracy", "runtime", "scale", "smoke"))
    parser.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1))
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    out = args.out.resolve()
    if out == ROOT or args.workers < 1:
        parser.error("Use a separate output directory and at least one worker.")
    out.mkdir(parents=True, exist_ok=True)
    if args.stage == "smoke":
        smoke(out)
    else:
        path = out / f"{args.stage}.csv.gz"
        pd.DataFrame(simulate(args.stage, args.workers)).to_csv(path, index=False)
        print(path)


if __name__ == "__main__":
    main()
