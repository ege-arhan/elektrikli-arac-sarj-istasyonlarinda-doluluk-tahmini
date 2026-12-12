import pandas as pd
import pytest

from src.evaluate_caltech import FEATURES, evaluate, score_rows, validation_threshold
from src.split import TEST_START


def test_validation_threshold_uses_f1():
    assert validation_threshold(pd.Series([0, 1, 0, 1]), [0.1, 0.4, 0.3, 0.8]) == 0.4
    with pytest.raises(ValueError):
        validation_threshold(pd.Series([0, 0]), [0.1, 0.2])


def test_scores_count_dolu_as_positive():
    frame = pd.DataFrame({"occupied": [0, 0, 1, 1]})
    full = frame["occupied"].ge(0)
    pred = pd.Series([0, 1, 1, 1])
    score = score_rows(frame, {"all": full}, {"model": pred}).iloc[0]
    assert (score.tn, score.fp, score.fn, score.tp) == (1, 1, 0, 2)
    assert score.recall == 1
    assert score.f1 == 0.8


def test_evaluate_splits_gap_history_without_dropping_rows():
    split = ["train"] * 40 + ["val"] * 4 + ["test"] * 4
    table = pd.DataFrame({name: [i % 2 for i in range(len(split))] for name in FEATURES})
    table["occupied"] = table["prev_hour"]
    table["split"] = split
    table["hour_utc"] = TEST_START + pd.to_timedelta(
        [-1] * 44 + [0, 167, 168, 169], unit="h",
    )
    threshold, metrics = evaluate(table, n_jobs=1)
    by_group = metrics.pivot(index="group", columns="model", values="rows")
    assert by_group.loc["test_all"].tolist() == [4, 4]
    assert by_group.loc["test_gap_history"].tolist() == [2, 2]
    assert by_group.loc["test_full_history"].tolist() == [2, 2]
    table.loc[table["split"].eq("test"), "occupied"] ^= 1
    assert evaluate(table, n_jobs=1)[0] == threshold
