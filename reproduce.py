"""Regenerate and verify the three figures in the submitted manuscript."""

import argparse
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True

from figures import EXPECTED, FILENAMES, KEYS, METHODS, OUTPUT, ROOT, RUNS, configure, draw, read, summarize
import numpy as np
import pandas as pd
from PIL import Image


def verify_draws(actual, reference):
    keys = [*KEYS, "rep"]
    left = actual.sort_values(keys).reset_index(drop=True)
    right = reference.sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(left[keys], right[keys], check_dtype=False, check_exact=True)
    np.testing.assert_allclose(left.loss, right.loss, rtol=1e-12, atol=2e-14)
    for column in ("seed", "sample_sha256"):
        recorded = right[column].notna()
        np.testing.assert_array_equal(left.loc[recorded, column], right.loc[recorded, column])


def runtime_ratios(table):
    largest = table[table.n.eq(100000)].set_index(["panel", "method"]).value
    return {law: {m: float(largest[panel, "EM/MLE"]/largest[panel, m]) for m in METHODS[:3]}
            for panel, law in (("a", "Gaussian"), ("b", "Student-t(5.5)"))}


def pixel_difference(generated, reference):
    with Image.open(generated) as a, Image.open(reference) as b:
        if a.size != b.size:
            return None
        return int(np.any(np.asarray(a.convert("RGB")) != np.asarray(b.convert("RGB")), axis=2).sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", type=int, choices=FILENAMES, help="Default: reproduce all three figures.")
    parser.add_argument("--runs", type=Path, help="Verify and plot new replicate records from simulate.py.")
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--strict-pixels", action="store_true", help="Require matching font and renderer pixels.")
    parser.add_argument("--new-runtime", action="store_true", help="Plot new serial timings without comparing seconds.")
    args = parser.parse_args()
    if args.new_runtime and (args.figure != 2 or args.runs is None or args.strict_pixels):
        parser.error("--new-runtime requires --figure 2 and --runs, without --strict-pixels.")
    destination = args.out.resolve()
    if destination == ROOT:
        parser.error("Choose an output directory other than the package root.")
    destination.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(destination / ".mplconfig"))
    configure()

    wanted = tuple(FILENAMES) if args.figure is None else (args.figure,)
    archived = read(RUNS)
    archived = archived[archived.figure.isin(wanted)]
    if args.runs is None:
        raw = archived
    else:
        raw = read(args.runs)
        raw = raw[raw.figure.isin(wanted)]
        verify_draws(raw, archived)
    result = summarize(raw)
    expected = read(EXPECTED)
    report = {"replicates": len(raw), "source": "included archive" if args.runs is None else str(args.runs),
              "new_runs_verified": args.runs is not None, "figures": {}}
    for number in wanted:
        actual = result[result.figure.eq(number)].reset_index(drop=True)
        if not args.new_runtime:
            reference = expected[expected.figure.eq(number)].sort_values(KEYS).reset_index(drop=True)
            pd.testing.assert_frame_equal(actual, reference, check_dtype=False, check_exact=False,
                                          rtol=1e-12, atol=2e-14)
        path = destination / FILENAMES[number]
        draw(number, actual, path)
        entry = {"points": len(actual), "verified_figure_values": not args.new_runtime}
        if number == 2:
            entry["em_over_gml_at_n_100000"] = runtime_ratios(actual)
        if not args.new_runtime:
            entry["changed_pixels"] = pixel_difference(path, ROOT / path.name)
        report["figures"][path.name] = entry
        print(path.name, entry)

    result.to_csv(destination / "figure_data.csv", index=False)
    (destination / "verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    mismatch = any("changed_pixels" in r and r["changed_pixels"] != 0 for r in report["figures"].values())
    if mismatch:
        message = "Rendered pixels differ; check installed fonts and renderer (see verification.json)."
        if args.strict_pixels:
            raise SystemExit(message)
        print(message, file=sys.stderr)


if __name__ == "__main__":
    main()
