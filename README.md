# Robust estimation of max-location models

Reproduction code for the manuscript by Yun Ma and Pengkun Yang, dated
December 9, 2026. The repository contains the adaptive two-step GML estimator,
the EM and method of moments baselines, and the simulations behind the
manuscript's three experimental figures.

## Setup and exact figure reproduction

From the repository root, create and activate the pinned [environment](environment.yml):

```sh
conda env create -f environment.yml
conda activate maxture80
python reproduce.py
```

The environment specifies Python 3.12.4, NumPy 1.26.4, SciPy 1.13.1, pandas
2.2.2, Matplotlib 3.8.4, Pillow 10.3.0, and FreeType 2.12.1. Verification was
performed on macOS. All computations are CPU only. The reference render uses
Times New Roman and the Matplotlib Agg backend. On systems with different
fonts or rendering libraries the figures may have different pixels even when
their numerical values agree. Use `python reproduce.py --strict-pixels` to
require identical pixels as well as identical plotting values.

[`reproduce.py`](reproduce.py) reads the included [`runs.csv.gz`](runs.csv.gz) (14,100 replicate records),
calculates the 366 published plot points and their error bars, and verifies
them against [`expected.csv`](expected.csv). It does not refit any estimators. It writes the
three figures, `figure_data.csv`, and `verification.json` to `output/` by
default; use `--out DIR` to choose another directory. The JSON also gives the
Figure 2 ratios of mean EM time to mean GML time at `n=100000`. The supplied
PNG references match the image pixels in the final manuscript.

| Manuscript result | Reference figure | Simulation command |
| --- | --- | --- |
| Figure 1, p. 7, Section 4: accuracy and robustness | [`fig1.png`](fig1.png) | `python simulate.py accuracy --workers 6` |
| Figure 2, p. 22, Appendix D: runtime | [`fig2.png`](fig2.png) | `python simulate.py runtime` |
| Figure 3, p. 23, Appendix D: effect of noise scale | [`noise_scale.png`](noise_scale.png) | `python simulate.py scale --workers 6` |

<details>
<summary>Preview Figure 1</summary>

![Clean accuracy and Cauchy contamination experiments from Figure 1](fig1.png)

</details>

## Refit from the simulation seeds

```sh
python simulate.py smoke

python simulate.py accuracy --workers 6
python reproduce.py --figure 1 --runs output/accuracy.csv.gz --out output/accuracy_replay

python simulate.py runtime
python reproduce.py --figure 2 --runs output/runtime.csv.gz --new-runtime --out output/runtime_replay

python simulate.py scale --workers 6
python reproduce.py --figure 3 --runs output/scale.csv.gz --out output/scale_replay
```

`smoke` checks 32 representative fitted results against the archived losses
and sample identifiers, including both noise laws, both contamination panels,
and the independent MoM simulations. Refitting from seeds can be much slower
than redrawing, especially for the larger Student samples. `--runs` checks
the replicate keys, losses, and available seed and sample fingerprints against
the archive before drawing. The runtime command uses one serial worker and
one numerical-library thread, rotating the method order across runs. New wall
times depend on the hardware and system load: `--new-runtime` verifies the
corresponding simulation and fit results, but does not compare elapsed seconds
or rendered pixels against the manuscript. The default redraw uses the exact
archived times.

## Simulation design and seed schedule

- **Figure 1(a,b):** Gaussian and Student t(5.5) noise, `k=5`, with the true
  locations equally spaced from -0.75 to 0.75. At each of the ten sizes
  `1000, 1668, 2783, 4642, 7743, 12915, 21544, 35938, 59948, 100000`, fit GML
  with `m=5,7,9` and EM on 50 paired samples (`rep=400,...,449`). For each
  replication, the smaller samples are prefixes of the same size 100,000
  draw. The seed is the first generated state of
  `SeedSequence([20260823, noise_code, rep])`, with Gaussian code 1 and
  Student code 2. Gaussian MoM uses 50 independent replications (`rep=0,...,49`)
  with this schedule. The archived Student MoM curve uses 30 independent
  replications per size, replayed with `RandomState(20260611)` in the original
  `(k, n, rep)` order, including the preceding `k=3` draws.
- **Figure 1(c,d):** `k=3`, `n=10000`, Gaussian max-location data with
  Cauchy(a, 1) replacement contamination. Panel (c) fixes `a=1` and varies
  the proportion from 0 to 0.08 over ten equally spaced values; panel (d)
  fixes the proportion at 0.02 and varies `a` from 0 to 5 over ten equally
  spaced values. Both grids are rounded to four decimal places. At each
  setting use 50 replications (`rep=0,...,49`) and
  `RandomState(20260617 + 10000000*p + 10000*round(10000*epsilon) +
  10*round(10000*a) + rep)` with `p=1` for (c) and `p=2` for (d).
  The recorded EM settings are 1,000 iterations at most, relative observed
  likelihood tolerance `1e-6`, and M-step tolerance `1e-5`.
- **Figure 2:** The same two noise laws, dimensions, sizes, and sample
  construction as Figure 1(a,b), with ten serial replications per point
  (`rep=500,...,509`) using the same `SeedSequence` formula. Report mean
  end-to-end fitting time in seconds and its Monte Carlo standard error.
  Static grids and candidate construction are outside the timed interval.
- **Figure 3:** Two-step GML with five prescribed smooth step functions,
  `k=m=5`, `n=1000,10000,100000`, and known scale
  `0.2, 0.3, 0.4, 0.5, 0.65, 0.8, 1, 1.5, 2, 3, 5`. Use 50 replications
  (`rep=900,...,949`) per noise law, scale, and size. The seed is the first
  generated state of `SeedSequence([20261114, 5, rep])`; the same stream is
  restarted at each scale, with nested sample sizes within each draw.

The `loss` field is the mean squared error across the location coordinates
for one replication. Figures 1 and 3 plot the square root of the mean of
this field across replications; their Monte Carlo standard errors use the
delta method. `expected.csv` contains the plotting summaries, not new inputs.

## Source files

- [`model.py`](model.py): max-location sampling, seed schedules, EM, and MoM.
- [`gml.py`](gml.py): test function dictionaries, greedy selection, adaptive two-step
  GML for Figures 1 and 2, and the fixed five function GML for Figure 3.
- [`simulate.py`](simulate.py): the three manuscript experiments and the seed check.
- [`figures.py`](figures.py): RMSE and timing aggregation, error bars, and plotting.
- [`reproduce.py`](reproduce.py): the plotting entry point and numerical verification.

The implementation retains the finite integration grids and empirical test
function evaluations used to generate the manuscript figures; it does not
apply any additional sample trimming.

## Citation

Yun Ma and Pengkun Yang (2026), *Robust estimation of max-location models*.
See [`CITATION.cff`](CITATION.cff) for machine-readable citation information.
