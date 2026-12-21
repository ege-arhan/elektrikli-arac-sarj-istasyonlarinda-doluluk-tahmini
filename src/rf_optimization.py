"""Caltech (ACN) Random Forest hiperparametre deneyi.

Ana deneyden ayrı bir ek deneydir; reports/faz2/acn.json ve model dosyalarına dokunmaz.
Izgara: n_estimators {50, 100, 150} x max_depth {8, 12}. Diğer parametreler, özellikler
ve zaman bölmeleri ana deneyle aynıdır. Her modelin eşiği doğrulama F1'ini en yüksek yapan
değerdir. En iyi model doğrulama F1'ine göre seçilir ve yalnız o test kümesinde ölçülür.

Çalıştırma: python -m src.rf_optimization
"""
import argparse
import itertools
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from src.faz2.data import dataset
from src.faz2.train import SEED, evaluate, optimal_threshold

GRID = dict(n_estimators=(50, 100, 150), max_depth=(8, 12))
FIXED = dict(min_samples_leaf=20, max_samples=.3, max_features="sqrt", n_jobs=6, random_state=SEED)
MAIN = dict(n_estimators=60, max_depth=12)
CSV = Path("reports/faz2/rf_optimization.csv")
FIG = Path("reports/figures/rf_optimization.png")
METRICS = ("f1", "precision", "recall", "accuracy")


def configs(grid=GRID):
    keys = list(grid)
    return [dict(zip(keys, values)) for values in itertools.product(*grid.values())]


def make_model(n_estimators, max_depth, **fixed):
    return RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, **{**FIXED, **fixed})


def fit_and_score(params, train, val, repeats=1):
    """Modeli eğitir ve doğrulamada puanlar. Süre, aynı tohumla `repeats` eğitimin medyanıdır."""
    times = []
    for _ in range(repeats):
        model = make_model(**params)
        start = time.perf_counter()
        model.fit(train["x"], train["y"])
        times.append(time.perf_counter() - start)
    fit_seconds = float(np.median(times))
    start = time.perf_counter()
    p = model.predict_proba(val["x"])[:, 1]
    predict_seconds = time.perf_counter() - start
    threshold = optimal_threshold(val["y"], p)
    scores = evaluate(val["y"], p, threshold)
    row = dict(params, threshold=threshold, fit_seconds=fit_seconds, val_predict_seconds=predict_seconds)
    row.update({f"val_{m}": scores[m] for m in METRICS})
    return model, row


def select_best(table):
    """Doğrulama F1'i en yüksek satır; eşitlikte daha az ağaç ve daha sığ model."""
    order = table.sort_values(["val_f1", "n_estimators", "max_depth"], ascending=[False, True, True])
    return order.index[0]


def run(grid=GRID, data=None, repeats=3):
    data = data or dataset("acn")
    train, val, test = data["train"], data["val"], data["test"]
    rows, models = [], []
    for params in configs(grid):
        model, row = fit_and_score(params, train, val, repeats)
        rows.append(row)
        models.append(model)
        print({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}, flush=True)
    table = pd.DataFrame(rows)
    best = select_best(table)
    table["selected"] = table.index == best
    p = models[best].predict_proba(test["x"])[:, 1]
    scores = evaluate(test["y"], p, float(table.at[best, "threshold"]))
    for m in METRICS:
        table[f"test_{m}"] = np.nan
        table.loc[best, f"test_{m}"] = scores[m]
    # Ana deney ayarı yalnız karşılaştırma satırıdır; seçime katılmaz.
    model, row = fit_and_score(MAIN, train, val, repeats)
    ref = evaluate(test["y"], model.predict_proba(test["x"])[:, 1], row["threshold"])
    row.update({f"test_{m}": ref[m] for m in METRICS}, selected=False)
    table["role"] = "grid"
    table = pd.concat([table, pd.DataFrame([dict(row, role="main_reference")])], ignore_index=True)
    return table


def plot(table, path=FIG):
    import matplotlib.pyplot as plt
    grid = table[table.role == "grid"]
    ref = table[table.role == "main_reference"].iloc[0]
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
    colors = {8: "#1f77b4", 12: "#ff7f0e"}
    for depth, part in grid.groupby("max_depth"):
        c = colors.get(depth)
        ax[0].plot(part.n_estimators, part.val_f1, "o-", color=c, label=f"max_depth={depth}")
        ax[1].plot(part.n_estimators, part.val_precision, "o-", color=c, label=f"precision, d={depth}")
        ax[1].plot(part.n_estimators, part.val_recall, "s--", color=c, label=f"recall, d={depth}")
        ax[2].plot(part.n_estimators, part.fit_seconds, "o-", color=c, label=f"max_depth={depth}")
    ax[0].axhline(ref.val_f1, color="grey", ls=":", label="Ana deney (60, 12)")
    best = grid[grid.selected].iloc[0]
    ax[0].scatter([best.n_estimators], [best.val_f1], s=160, facecolors="none", edgecolors="red", label="Seçilen")
    ax[0].set(title="Doğrulama F1 (dar eksen)", xlabel="Ağaç sayısı", ylabel="F1")
    spread = grid.val_f1.max() - grid.val_f1.min()
    ax[0].text(.02, .03, f"En iyi ile en kötü fark: {spread:.4f}", transform=ax[0].transAxes, fontsize=8)
    ax[1].set(title="Doğrulama Precision / Recall", xlabel="Ağaç sayısı")
    ax[2].set(title="Eğitim süresi (3 tekrarın medyanı)", xlabel="Ağaç sayısı", ylabel="Saniye")
    for a in ax:
        a.set_xticks(GRID["n_estimators"])
        a.legend(fontsize=8)
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Caltech RF ızgara deneyi (eşik doğrulamada seçildi)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=CSV)
    args = parser.parse_args()
    table = run()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False, float_format="%.6f")
    plot(table)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
