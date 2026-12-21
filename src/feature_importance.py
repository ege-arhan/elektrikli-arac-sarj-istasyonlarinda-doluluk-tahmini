"""Caltech (ACN) Random Forest özellik önemi.

Ana deneyin RF ayarı (60 ağaç, derinlik 12, tohum 42) yeniden eğitilir; ana deney
dosyaları değişmez. İki ölçü raporlanır:
- impurity: RF'nin eğitimde Gini azalmasına dayalı yerleşik önemi,
- permutation: doğrulama kümesinde bir sütun karıştırılınca F1'deki düşüş. Eşik,
  karıştırılmamış doğrulama tahminlerinde seçilir ve sabit tutulur.
Birbiriyle ilişkili kısa gecikmeler tek tek karıştırılınca önemleri düşük çıkabilir; bu
yüzden aynı bilgiyi taşıyan sütunlar ayrıca grup olarak da karıştırılır.

Çalıştırma: python -m src.feature_importance
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import metrics

from src.faz2.data import FEATURES, dataset
from src.faz2.train import optimal_threshold
from src.rf_optimization import MAIN, make_model

CSV = Path("reports/faz2/feature_importance.csv")
FIG = Path("reports/figures/feature_importance.png")
GROUPS = {
    "kisa_gecmis (lag1-3, mean6)": ["lag1", "lag2", "lag3", "mean6"],
    "gunluk (lag24, mean24)": ["lag24", "mean24"],
    "takvim (saat, gun, hafta sonu)": ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "weekend"],
}


def f1_at(model, x, y, threshold):
    return metrics.f1_score(y, model.predict_proba(x)[:, 1] >= threshold)


def permutation_drop(model, x, y, threshold, columns, repeats=5, seed=0):
    """Verilen sütunlar birlikte, satırlar arasında karıştırılınca F1 düşüşü (ortalama, std)."""
    rng = np.random.default_rng(seed)
    base = f1_at(model, x, y, threshold)
    drops = []
    for _ in range(repeats):
        shuffled = x.copy()
        order = rng.permutation(len(x))
        shuffled[:, columns] = x[order][:, columns]
        drops.append(base - f1_at(model, shuffled, y, threshold))
    return float(np.mean(drops)), float(np.std(drops))


def run(data=None, repeats=5):
    data = data or dataset("acn")
    train, val = data["train"], data["val"]
    model = make_model(**MAIN).fit(train["x"], train["y"])
    threshold = optimal_threshold(val["y"], model.predict_proba(val["x"])[:, 1])
    rows = []
    for i, name in enumerate(FEATURES):
        mean, std = permutation_drop(model, val["x"], val["y"], threshold, [i], repeats, seed=i)
        rows.append(dict(kind="feature", name=name, impurity=float(model.feature_importances_[i]),
                         permutation_f1_drop=mean, permutation_std=std))
    table = pd.DataFrame(rows).sort_values("permutation_f1_drop", ascending=False)
    table["permutation_rank"] = np.arange(1, len(table) + 1)
    table["impurity_rank"] = table.impurity.rank(ascending=False, method="min").astype(int)
    groups = []
    for j, (name, cols) in enumerate(GROUPS.items()):
        mean, std = permutation_drop(model, val["x"], val["y"], threshold,
                                     [FEATURES.index(c) for c in cols], repeats, seed=100 + j)
        groups.append(dict(kind="group", name=name, impurity=float(model.feature_importances_[
            [FEATURES.index(c) for c in cols]].sum()), permutation_f1_drop=mean, permutation_std=std))
    table = pd.concat([table, pd.DataFrame(groups)], ignore_index=True)
    table["val_f1_base"] = f1_at(model, val["x"], val["y"], threshold)
    table["threshold"] = threshold
    return table


def plot(table, path=FIG):
    import matplotlib.pyplot as plt
    feat = table[table.kind == "feature"].sort_values("permutation_f1_drop")
    fig, ax = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    y = np.arange(len(feat))
    ax[0].barh(y, feat.impurity, color="#4c72b0")
    ax[0].set(title="RF yerleşik önemi (Gini)", xlabel="Önem payı", yticks=y, yticklabels=feat.name)
    ax[1].barh(y, feat.permutation_f1_drop, xerr=feat.permutation_std, color="#dd8452")
    ax[1].axvline(0, color="black", lw=.8)
    ax[1].set(title="Permutation importance (doğrulama)", xlabel="F1 düşüşü")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Caltech RF: 12 özelliğin etkisi (ana ayar 60 ağaç, derinlik 12)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")


def main():
    table = run()
    CSV.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(CSV, index=False, float_format="%.6f")
    plot(table)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
