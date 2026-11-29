#!/usr/bin/env python3
"""Measure p-value underflow and its BH impact in a completed genome run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import duckdb
import numpy as np

from gene_analysis.analysis.fdr import two_sided_t_log_p


def _quote(path: Path) -> str:
    return "'" + str(path).replace("'", "''") + "'"


def diagnose(run_directory: Path) -> dict:
    manifest = json.loads((run_directory / "manifest.json").read_text(encoding="utf-8"))
    degrees_of_freedom = int(manifest["samples"] - manifest["model_parameters"])
    raw = run_directory / "raw" / "*.parquet"
    with duckdb.connect() as connection:
        totals = connection.execute(f"""
            SELECT count(*) AS tests,
                   count(*) FILTER (WHERE raw_p_value = 0) AS zero_p_values,
                   count(*) FILTER (WHERE NOT isfinite(raw_p_value)) AS failed_tests,
                   min(raw_p_value) FILTER (WHERE raw_p_value > 0) AS smallest_positive_p
            FROM read_parquet({_quote(raw)})
        """).fetchone()
        statistics = connection.execute(f"""
            SELECT statistic
            FROM read_parquet({_quote(raw)})
            WHERE raw_p_value = 0 AND isfinite(statistic)
        """).fetchnumpy()["statistic"]

    tests, zero_count, failed, smallest_positive = totals
    result = {
        "run_directory": str(run_directory),
        "degrees_of_freedom": degrees_of_freedom,
        "tests": int(tests),
        "failed_tests": int(failed),
        "linear_zero_p_values": int(zero_count),
        "smallest_positive_linear_p": smallest_positive,
    }
    if not len(statistics):
        result["conclusion"] = "No finite test statistic produced an underflowed p-value."
        return result

    log_p = np.sort(two_sided_t_log_p(statistics, degrees_of_freedom))
    ranks = np.arange(1, len(log_p) + 1, dtype=np.float64)
    candidates = log_p + np.log(tests) - np.log(ranks)
    if smallest_positive is not None:
        boundary = np.log(smallest_positive) + np.log(tests) - np.log(len(log_p) + 1)
        carry = min(0.0, boundary)
    else:
        carry = 0.0
    log_q = np.minimum(np.minimum.accumulate(candidates[::-1])[::-1], carry)
    cutoffs = [1e-5, 1e-6, 1e-7, 1e-8, 1e-10, 1e-14]
    result.update({
        "finite_log_p_values_recovered": int(np.isfinite(log_p).sum()),
        "negative_log10_p_range": [
            float(-log_p[-1] / np.log(10)), float(-log_p[0] / np.log(10))
        ],
        "negative_log10_bh_q_range": [
            float(-log_q[-1] / np.log(10)), float(-log_q[0] / np.log(10))
        ],
        "underflowed_hits_passing_reconstructed_bh_cutoffs": {
            f"{cutoff:g}": int(np.count_nonzero(log_q <= np.log(cutoff)))
            for cutoff in cutoffs
        },
        "ranking_restored": True,
        "note": (
            "This diagnoses linear underflow only. It does not rescue fits rejected "
            "by the expression or residual-variance quality controls."
        ),
    })
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = diagnose(args.run_dir)
    rendered = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
