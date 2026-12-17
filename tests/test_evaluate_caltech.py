from io import StringIO

import pandas as pd
import pytest

from src.evaluate_caltech import (
    FEATURES, FIRST_RECORDED_HOUR, evaluate, score_rows, validation_threshold,
)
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


def test_false_free_rate_uses_predicted_free_as_denominator():
    frame = pd.DataFrame({"occupied": [0, 0, 0, 1, 1]})
    predictions = {"mixed": pd.Series([0, 0, 1, 0, 1]), "never_free": pd.Series([1] * 5)}
    scores = score_rows(frame, {"all": frame["occupied"].ge(0)}, predictions).set_index("model")
    assert scores.loc["mixed", "recall"] == 0.5
    assert scores.loc["mixed", "false_free_rate"] == pytest.approx(1 / 3)
    assert pd.isna(scores.loc["never_free", "false_free_rate"])


def test_occupied_metrics_distinguish_no_positive_labels_from_missed_labels():
    frame = pd.DataFrame({"occupied": [0, 0, 1]})
    groups = {"no_positive": frame.index < 2, "all": frame.index >= 0}
    predictions = {"never_occupied": pd.Series([0, 0, 0]), "false_alarm": pd.Series([1, 0, 0])}
    report = score_rows(frame, groups, predictions)
    scores = report.set_index(["group", "model"])

    for model in predictions:
        gap = scores.loc[("no_positive", model)]
        assert gap.occupied == 0
        assert pd.isna(gap.recall)
        assert pd.isna(gap.f1)
        assert gap.false_free_rate == 0
        assert scores.loc[("all", model), "recall"] == 0
        assert scores.loc[("all", model), "f1"] == 0
    assert scores.loc[("no_positive", "false_alarm"), "fp"] == 1

    # Disariya yazilan rapor da olculemeyen degeri bos tutar.
    exported = pd.read_csv(StringIO(report.to_csv(index=False)))
    assert exported.loc[exported.group.eq("no_positive"), ["recall", "f1"]].isna().all().all()


def test_evaluate_splits_gap_history_without_dropping_rows():
    split = ["train"] * 40 + ["val"] * 4 + ["test"] * 6
    table = pd.DataFrame({name: [i % 2 for i in range(len(split))] for name in FEATURES})
    table["occupied"] = table["prev_hour"]
    table["split"] = split
    table["hour_utc"] = TEST_START + pd.to_timedelta(
        [-1] * 44 + [0, 167, 168, 429, 430, 431], unit="h",
    )
    threshold, metrics = evaluate(table, n_jobs=1)
    by_group = metrics.pivot(index="group", columns="model", values="rows")
    assert FIRST_RECORDED_HOUR == TEST_START + pd.Timedelta(hours=430)
    assert by_group.loc["test_all"].tolist() == [6, 6, 6]
    assert by_group.loc["test_first_168h"].tolist() == [2, 2, 2]
    assert by_group.loc["test_after_first_168h"].tolist() == [4, 4, 4]
    assert by_group.loc["test_after_records_resume"].tolist() == [2, 2, 2]
    baseline = metrics.set_index(["group", "model"]).loc[("test_all", "always_free")]
    assert (baseline.tn, baseline.fp, baseline.fn, baseline.tp) == (3, 0, 3, 0)
    assert baseline.recall == baseline.f1 == 0
    assert baseline.false_free_rate == 0.5
    table.loc[table["split"].eq("test"), "occupied"] ^= 1
    assert evaluate(table, n_jobs=1)[0] == threshold
