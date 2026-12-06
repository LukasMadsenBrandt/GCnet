import numpy as np
import pandas as pd

from scripts.pipeline.add_common_pair_normality import (
    MODELS,
    NORMALITY_COLUMNS,
    _adjust,
    _augment_common,
)


def test_common_normality_adjustment_and_augmentation_use_shared_rows(tmp_path):
    bh, storey, estimate = _adjust(np.array([0.01, 0.2, np.nan]))
    np.testing.assert_allclose(bh[:2], [0.03, 0.3])
    assert np.isnan(bh[2]) and np.isnan(storey[2])
    assert estimate["p_values_used"] == 3

    common = pd.DataFrame({"pair_id": [1, 2], "source_id": [0, 1], "target_id": [1, 2]})
    for model in MODELS:
        for column in NORMALITY_COLUMNS:
            common[f"{model}_{column}"] = -1.0
    common_path = tmp_path / "common.parquet"
    common.to_parquet(common_path, index=False)
    paths = {}
    for index, model in enumerate(MODELS):
        frame = pd.DataFrame(
            {
                "pair_id": [1, 2],
                "shapiro_w": [0.9 + index / 100, 0.8],
                "shapiro_p_value": [0.1, 0.2],
                "shapiro_bh_q_value": [0.2, 0.2],
                "shapiro_storey_q_value": [0.15, 0.15],
            }
        )
        paths[model] = tmp_path / f"{model}.parquet"
        frame.to_parquet(paths[model], index=False)

    parquet, csv = _augment_common(common_path, paths, tmp_path)
    assert parquet.name == "common_with_common_normality.parquet"
    assert csv.name == "common_with_common_normality.csv"
    result = pd.read_parquet(parquet)
    assert len(result) == 2
    assert result.model0_shapiro_w.iloc[0] == 0.9
    assert result.model2_shapiro_w.iloc[0] == 0.92
    assert (result.filter(like="shapiro_p_value") >= 0).all().all()
    assert len(pd.read_csv(csv)) == 2

    plain_path = tmp_path / "plain.parquet"
    common[["pair_id", "source_id", "target_id"]].to_parquet(plain_path, index=False)
    plain_parquet, _plain_csv = _augment_common(plain_path, paths, tmp_path)
    plain = pd.read_parquet(plain_parquet)
    assert len(plain) == 2
    assert plain.model1_shapiro_storey_q_value.tolist() == [0.15, 0.15]
