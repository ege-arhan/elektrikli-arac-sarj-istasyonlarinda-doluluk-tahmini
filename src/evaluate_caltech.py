"""Caltech icin kronolojik test: hep bos, onceki saat ve random forest."""

from argparse import ArgumentParser
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, precision_recall_curve

from src.features.lags import MAX_LAG, build_model_table
from src.load_data import build_occupancy_matrix, load_caltech_sessions
from src.split import TEST_START, assign_split


# 03_kapsama_2020: ilk Kasim baglantisi 21:37:02 UTC.
# Mevcut doluluk tanimi baglanti zamanini bir sonraki saate yuvarlar.
FIRST_RECORDED_HOUR = pd.Timestamp("2020-11-18 22:00", tz="UTC")


FEATURES = [
    "prev_hour", "prev_day", "prev_week", "mean_6h", "mean_24h",
    "hour_local", "day_of_week_local", "is_weekend_local",
    "is_holiday", "is_academic_break", "month_local", "station_code",
]


def validation_threshold(y, probability):
    """F1 esigini yalniz dogrulama etiketleriyle sec."""
    if y.nunique() != 2:
        raise ValueError("Dogrulama bolmesinde iki sinif da bulunmali.")
    precision, recall, thresholds = precision_recall_curve(y, probability)
    f1 = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
    return float(thresholds[f1.argmax()])


def score_rows(frame, groups, predictions):
    """Her model icin ayni satirlar ve dolu sinifi metrikleri."""
    def ratio(a, b):
        return a / b if b else 0.0

    rows = []
    for group, mask in groups.items():
        y = frame.loc[mask, "occupied"]
        if y.empty:
            continue
        for model, pred in predictions.items():
            tn, fp, fn, tp = map(int, confusion_matrix(y, pred.loc[mask], labels=[0, 1]).ravel())
            occupied = tp + fn
            rows.append({
                "group": group, "model": model, "rows": len(y), "occupied": occupied,
                "accuracy": ratio(tp + tn, len(y)),
                "precision": ratio(tp, tp + fp),
                "recall": tp / occupied if occupied else None,
                # Dolu ornek yoksa F1 bu kesitte dolu sinifi kiyaslamasi degil.
                "f1": 2 * tp / (2 * tp + fp + fn) if occupied else None,
                "false_free_rate": fn / (tn + fn) if tn + fn else None,
                "tn": tn, "fp": fp, "fn": fn, "tp": tp,
            })
    return pd.DataFrame(rows)


def evaluate(table, *, n_jobs=2):
    train = table.loc[table["split"].eq("train")]
    val = table.loc[table["split"].eq("val")]
    test = table.loc[table["split"].eq("test")]
    if train["occupied"].nunique() != 2 or val["occupied"].nunique() != 2 or test.empty:
        raise ValueError("Iki sinifli train/val ve bos olmayan test bolmesi gerekli.")

    forest = RandomForestClassifier(
        n_estimators=100, max_depth=12, min_samples_leaf=20,
        max_samples=0.3, n_jobs=n_jobs, random_state=42,
    )
    forest.fit(train[FEATURES], train["occupied"])
    threshold = validation_threshold(val["occupied"], forest.predict_proba(val[FEATURES])[:, 1])
    forest_test = pd.Series(
        forest.predict_proba(test[FEATURES])[:, 1] >= threshold, index=test.index,
    )
    warmup = test["hour_utc"] < TEST_START + pd.Timedelta(hours=MAX_LAG)
    groups = {
        "test_all": test["split"].eq("test"),
        "test_first_168h": warmup,
        "test_after_first_168h": ~warmup,
        "test_after_records_resume": test["hour_utc"].ge(FIRST_RECORDED_HOUR),
    }
    return threshold, score_rows(test, groups, {
        "always_free": pd.Series(0, index=test.index),
        "prev_hour": test["prev_hour"],
        "random_forest": forest_test,
    })


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--out", type=Path, default=Path("reports/caltech_test_metrics.csv"))
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()

    occupancy = build_occupancy_matrix(load_caltech_sessions(args.data_dir))
    table = build_model_table(occupancy)
    table["split"] = table["hour_utc"].map(assign_split(occupancy.index))
    threshold, report = evaluate(table, n_jobs=args.jobs)
    report["rf_validation_threshold"] = threshold
    args.out.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(args.out, index=False)
    print(f"RF dogrulama esigi: {threshold:.6f}")
    print(report.round(4).to_string(index=False, na_rep="N/A"))
    print(f"Sonuclar: {args.out}")


if __name__ == "__main__":
    main()
