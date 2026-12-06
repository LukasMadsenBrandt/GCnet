#!/usr/bin/env python3
"""Export formal and explicitly exploratory candidates for one marker gene."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def _safe_name(value: str) -> str:
    return "".join(character if character.isalnum() else "_" for character in value)


def export_candidates(
    run_directory: Path,
    marker: str,
    method: str,
    top: int,
    output_directory: Path,
) -> dict:
    """Write separate formal and exploratory marker tables."""
    if top < 1:
        raise ValueError("top must be at least one")
    if method not in {"bh", "storey"}:
        raise ValueError("method must be 'bh' or 'storey'")

    root = run_directory.resolve()
    if (root / "genome_fdr").is_dir():
        root /= "genome_fdr"
    selection = json.loads((root / "selection.json").read_text())
    cutoff = float(selection["methods"][method]["cutoff"])
    q_column = "storey_q_value" if method == "storey" else "bh_adjusted_p_value"
    safe_marker = _safe_name(marker)
    source = root / "model_comparison" / f"marker_{safe_marker}_all_pairs.parquet"
    if not source.is_file():
        raise FileNotFoundError(source)

    frame = pd.read_parquet(source)
    required = {
        "pair_id", "Genefrom", "Geneto", "raw_p_value", q_column,
        "coefficient", "standard_error", "statistic", "adjusted_r_squared",
        "aic", "bic",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Marker table is missing columns: {sorted(missing)}")
    if not ((frame["Genefrom"] == marker) | (frame["Geneto"] == marker)).all():
        raise ValueError(f"Marker table contains pairs that do not involve {marker}")

    frame.insert(0, "marker", marker)
    frame.insert(
        1,
        "direction",
        frame["Genefrom"].eq(marker).map({True: "outgoing", False: "incoming"}),
    )
    frame.insert(
        2,
        "neighbor_gene",
        frame["Geneto"].where(frame["Genefrom"].eq(marker), frame["Genefrom"]),
    )
    frame.insert(3, "adjustment_method", method)
    frame.insert(4, "automatic_cutoff", cutoff)
    frame.insert(5, "q_to_cutoff_ratio", frame[q_column] / cutoff)
    frame = frame.sort_values(
        [q_column, "raw_p_value", "direction", "neighbor_gene"], kind="stable"
    )

    formal = frame[frame[q_column] <= cutoff].copy()
    formal.insert(6, "selection_status", "formally_selected")
    exploratory = frame[frame[q_column] > cutoff].head(top).copy()
    exploratory.insert(6, "selection_status", "exploratory_not_selected")

    leading = [
        "marker", "direction", "neighbor_gene", "selection_status",
        "adjustment_method", "automatic_cutoff", "q_to_cutoff_ratio",
        "Genefrom", "Geneto", "raw_p_value", q_column, "adjusted_r_squared",
        "aic", "bic", "coefficient", "standard_error", "statistic", "pair_id",
    ]
    trailing = [column for column in frame.columns if column not in leading]
    formal = formal[leading + trailing]
    exploratory = exploratory[leading + trailing]

    output_directory.mkdir(parents=True, exist_ok=True)
    prefix = f"{safe_marker}_{method}"
    formal_path = output_directory / f"{prefix}_formal.csv"
    exploratory_path = output_directory / f"{prefix}_exploratory_top{top}.csv"
    formal.to_csv(formal_path, index=False)
    exploratory.to_csv(exploratory_path, index=False)

    summary = {
        "marker": marker,
        "adjustment_method": method,
        "automatic_cutoff": cutoff,
        "estimable_directed_pairs": int(len(frame)),
        "formal_connections": int(len(formal)),
        "exploratory_candidates": int(len(exploratory)),
        "minimum_adjusted_value": (
            None if frame.empty else float(frame.iloc[0][q_column])
        ),
        "formal_file": formal_path.name,
        "exploratory_file": exploratory_path.name,
    }
    (output_directory / f"{prefix}_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    (output_directory / "README.md").write_text(
        "# Marker candidate exports\n\n"
        f"`{formal_path.name}` contains connections passing the genome-wide "
        f"{method} automatic cutoff of {cutoff:.12g}.\n\n"
        f"`{exploratory_path.name}` contains the strongest {top} remaining "
        "connections. These rows did not pass the automatic cutoff and must not "
        "be described as significant. `q_to_cutoff_ratio` records how far each "
        "adjusted value lies above the formal cutoff. Incoming means neighbor to "
        "marker; outgoing means marker to neighbor.\n",
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--marker", required=True)
    parser.add_argument("--method", choices=("bh", "storey"), default="storey")
    parser.add_argument("--top", type=int, default=25)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = export_candidates(
        args.run_dir, args.marker, args.method, args.top, args.output
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
