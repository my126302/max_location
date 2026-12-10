# Robust estimation of max-location models

Reproduction code for the paper "Robust estimation of max-location models" (https://arxiv.org/abs/2612.14577).

## Setup and exact figure reproduction

From the repository root, create and activate the pinned [environment](environment.yml):

```sh
conda env create -f environment.yml
conda activate maxture80
python reproduce.py
```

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

## Source files

- [`model.py`](model.py): max-location sampling, seed schedules, and baseline estimators.
- [`gml.py`](gml.py): test function dictionaries, greedy selection, adaptive two-step
  GML for Figures 1 and 2, and the fixed five function GML for Figure 3.
- [`simulate.py`](simulate.py): the three manuscript experiments and the seed check.
- [`figures.py`](figures.py): RMSE and timing aggregation, error bars, and plotting.
- [`reproduce.py`](reproduce.py): the plotting entry point and numerical verification.


