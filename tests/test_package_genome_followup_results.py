import json

import numpy as np
import pandas as pd

from scripts.pipeline.package_genome_followup_results import package


GENES = ("ZEB2", "ZBTB18", "MECP2", "OTHER")


def _decode(pair_id, n):
    source = pair_id // (n - 1)
    offset = pair_id % (n - 1)
    target = offset + (offset >= source)
    return source, target


def _make_run(base, model, parameters, cutoff):
    root = base / model / "genome_fdr"
    (root / "raw").mkdir(parents=True)
    (root / "adjusted").mkdir()
    normality_dir = root / "model_comparison" / "residual_normality"
    normality_dir.mkdir(parents=True)
    genes = pd.DataFrame(
        {
            "gene_id": range(4),
            "gene": GENES,
            "target_sum_squares": [10.0, 11.0, 12.0, 13.0],
            "reference_seed": [True, True, True, False],
        }
    )
    genes.to_csv(root / "genes.csv", index=False)
    ids = np.arange(12, dtype=np.int64)
    source, target = _decode(ids, 4)
    raw = pd.DataFrame(
        {
            "pair_id": ids,
            "coefficient": 0.1 + ids,
            "standard_error": np.full(12, 0.5),
            "statistic": 1.0 + ids,
            "raw_p_value": np.linspace(1e-8, 1e-4, 12),
            "residual_sum_squares": 1.0 + ids / 10 + parameters / 100,
        }
    )
    raw.to_parquet(root / "raw" / "part.parquet", index=False)
    adjusted = pd.DataFrame(
        {
            "pair_id": ids,
            "source_id": source.astype(np.int32),
            "target_id": target.astype(np.int32),
            "raw_p_value": raw.raw_p_value,
            "bh_adjusted_p_value": np.full(12, 0.01),
            "storey_q_value": np.full(12, 0.01),
        }
    )
    adjusted.to_parquet(root / "adjusted" / "part.parquet", index=False)
    normality = pd.DataFrame(
        {
            "pair_id": ids,
            "shapiro_w": np.full(12, 0.95),
            "shapiro_p_value": np.full(12, 0.2),
            "shapiro_bh_q_value": np.full(12, 0.3),
            "shapiro_storey_q_value": np.full(12, 0.25),
        }
    )
    normality.to_parquet(normality_dir / "residual_normality.parquet", index=False)

    selected_ids = np.array([0, 3, 4])
    selected = raw.loc[selected_ids].merge(adjusted, on=["pair_id", "raw_p_value"])
    selected["source_id"] = source[selected_ids]
    selected["target_id"] = target[selected_ids]
    selected["Genefrom"] = [GENES[index] for index in source[selected_ids]]
    selected["Geneto"] = [GENES[index] for index in target[selected_ids]]
    selected["aic"] = selected.residual_sum_squares + parameters
    selected["bic"] = selected.residual_sum_squares + 2 * parameters
    selected["adjusted_r_squared"] = 0.5
    selected = selected.merge(normality, on="pair_id")
    selected.to_parquet(
        normality_dir / "significant_pairs_storey_with_normality.parquet", index=False
    )
    for marker in GENES[:3]:
        marker_rows = selected[
            selected.Genefrom.eq(marker) | selected.Geneto.eq(marker)
        ]
        marker_rows.to_parquet(
            normality_dir / f"marker_{marker}_storey_with_normality.parquet",
            index=False,
        )
    (root / "manifest.json").write_text(
        json.dumps(
            {
                "interaction_model": model,
                "samples": 35,
                "tests": 12,
                "family": "test family",
                "model_parameters": parameters,
            }
        )
    )
    (root / "selection.json").write_text(
        json.dumps({"methods": {"storey": {"cutoff": cutoff}}})
    )
    return root


def test_followup_package_exports_marker_common_and_component_files(tmp_path):
    roots = {
        "model0": _make_run(tmp_path, "model0", 5, 0.02),
        "model1": _make_run(tmp_path, "model1", 6, 0.03),
        "model2": _make_run(tmp_path, "model2", 4, 0.015),
    }
    output = package(roots, tmp_path / "review", common_cutoff=0.01)

    counts = pd.read_csv(output / "automatic_marker_counts.csv")
    assert len(counts) == 9
    assert counts.loc[counts.marker.eq("MECP2"), "connections"].min() == 1
    overlap = pd.read_csv(output / "automatic_marker_overlap.csv")
    assert overlap.model1_is_subset_of_both.all()
    assert overlap.loc[overlap.marker.eq("ZEB2"), "all_three_connections"].iloc[0] == 2

    common = pd.read_parquet(output / "common_pairs_storey_shared_cutoff.parquet")
    assert len(common) == 12
    assert {"model0_aic", "model1_bic", "model2_adjusted_r_squared"} <= set(common)
    assert common.model0_shapiro_p_value.notna().all()

    edges = pd.read_parquet(
        output / "model1_storey_automatic_edges_with_components.parquet"
    )
    assert edges.component_id.nunique() == 1
    assert edges.component_id.iloc[0] == 1
    membership = pd.read_csv(output / "model1_storey_automatic_gene_components.csv")
    assert membership.loc[membership.gene.eq("OTHER"), "component_size"].iloc[0] == 1
    assert not membership.loc[
        membership.gene.eq("OTHER"), "has_significant_connection"
    ].iloc[0]
