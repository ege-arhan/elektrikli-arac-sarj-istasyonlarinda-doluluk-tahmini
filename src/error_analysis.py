"""Caltech (ACN) Random Forest hata analizi.

Ana deneyin RF ayarı (60 ağaç, derinlik 12, tohum 42) yeniden eğitilir, eşik doğrulamada
seçilir ve test kümesi tahmin edilir. Karışıklık matrisi reports/faz2/acn.json ile
karşılaştırılır; ana deney dosyaları değişmez.

Çıktılar:
- reports/faz2/hourly_error_analysis.csv: Los Angeles yerel saatine ve gün tipine göre
  hata oranı, yanlış dolu (FP), yanlış boş (FN), F1; aynı hücrelerde son saat kuralı.
- reports/faz2/error_examples.tsv: üç doğru ve üç yanlış gerçek tahmin örneği.
- reports/figures/hourly_error_analysis.png

Çalıştırma: python -m src.error_analysis
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.faz2.data import FEATURES, dataset
from src.faz2.train import evaluate, optimal_threshold
from src.rf_optimization import MAIN, make_model

CSV = Path("reports/faz2/hourly_error_analysis.csv")
EXAMPLES = Path("reports/faz2/error_examples.tsv")
FIG = Path("reports/figures/hourly_error_analysis.png")
TZ = "America/Los_Angeles"


def frame(split, prob, threshold):
    """Satır başına bir gözlem: zaman, istasyon sırası, gerçek, tahmin ve özellikler."""
    units = len(split["id"])
    times = pd.to_datetime(np.repeat(split["hour"], units), utc=True).tz_convert(TZ)
    df = pd.DataFrame(split["x"], columns=FEATURES)
    df["time"] = times
    df["unit"] = np.tile(np.arange(units), len(split["hour"]))
    df["y"] = split["y"].astype(int)
    df["prob"] = prob
    df["pred"] = (prob >= threshold).astype(int)
    df["persistence"] = (df.lag1 >= .5).astype(int)
    df["local_hour"] = df.time.dt.hour
    df["day_type"] = np.where(df.time.dt.dayofweek >= 5, "weekend", "weekday")
    return df


def outcome(y, pred):
    return np.select([(y == 1) & (pred == 1), (y == 0) & (pred == 0), (y == 0) & (pred == 1)],
                     ["TP", "TN", "FP"], "FN")


def summarize(df, pred="pred"):
    y, p = df.y.to_numpy(), df[pred].to_numpy()
    tp, fp = int(((y == 1) & (p == 1)).sum()), int(((y == 0) & (p == 1)).sum())
    fn, tn = int(((y == 1) & (p == 0)).sum()), int(((y == 0) & (p == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else np.nan
    recall = tp / (tp + fn) if tp + fn else np.nan
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else np.nan
    return dict(n=len(y), positives=tp + fn, tp=tp, fp=fp, fn=fn, tn=tn,
                error_rate=(fp + fn) / len(y), false_occupied_rate=fp / (fp + tn) if fp + tn else np.nan,
                false_empty_rate=fn / (fn + tp) if fn + tp else np.nan,
                precision=precision, recall=recall, f1=f1)


def hourly(df):
    rows = []
    for day_type, part in [("all", df)] + list(df.groupby("day_type")):
        for hour, cell in part.groupby("local_hour"):
            row = dict(day_type=day_type, local_hour=int(hour), **summarize(cell))
            base = summarize(cell, "persistence")
            row.update(persistence_error_rate=base["error_rate"], persistence_f1=base["f1"])
            rows.append(row)
    return pd.DataFrame(rows)


def extremes(table, min_positives=50):
    """F1'e göre en iyi ve en kötü saat (az pozitifli saatler dışarıda)."""
    part = table[(table.day_type == "all") & (table.positives >= min_positives)]
    return int(part.loc[part.f1.idxmax(), "local_hour"]), int(part.loc[part.f1.idxmin(), "local_hour"])


def examples(df):
    """Üç doğru ve üç yanlış örnek; seçim kuralı sabit, sonuç tekrarlanabilir."""
    df = df.assign(outcome=outcome(df.y.to_numpy(), df.pred.to_numpy()))
    picks = [
        ("Doğru: süren kullanım", df[(df.outcome == "TP") & (df.lag1 == 1)].sort_values("prob").iloc[[-1]]),
        ("Doğru: yeni başlayan kullanım", df[(df.outcome == "TP") & (df[["lag1", "lag2", "lag3"]].sum(axis=1) == 0)]
         .sort_values("prob").iloc[[-1]]),
        ("Doğru: boş kalan, geçen hafta doluydu", df[(df.outcome == "TN") & (df.lag168 == 1)].sort_values("prob").iloc[[0]]),
        ("Yanlış dolu: kullanım bitti", df[(df.outcome == "FP") & (df.lag1 == 1)].sort_values("prob").iloc[[-1]]),
        ("Yanlış boş: yeni başlayan kullanım", df[(df.outcome == "FN") & (df[["lag1", "lag2", "lag3"]].sum(axis=1) == 0)]
         .sort_values("prob").iloc[[0]]),
        ("Yanlış boş: süren kullanım kaçtı", df[(df.outcome == "FN") & (df.lag1 == 1)].sort_values("prob").iloc[[0]]),
    ]
    out = pd.concat([p.assign(case=name) for name, p in picks])
    out["time"] = out.time.dt.strftime("%Y-%m-%d %H:%M %Z")
    cols = ["case", "time", "unit", "y", "pred", "prob", "lag1", "lag2", "lag3", "lag24", "lag168", "mean6", "mean24"]
    return out[cols].round(4)


def plot(table, path=FIG):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
    for day_type, label, color in (("weekday", "Hafta içi", "#1f77b4"), ("weekend", "Hafta sonu", "#ff7f0e")):
        part = table[table.day_type == day_type]
        ax[0].plot(part.local_hour, 100 * part.error_rate, "o-", color=color, label=label)
        ax[1].plot(part.local_hour, part.f1, "o-", color=color, label=f"RF, {label.lower()}")
        ax[1].plot(part.local_hour, part.persistence_f1, ":", color="black", lw=1,
                   label="Son saat kuralı" if day_type == "weekday" else None)
    allp = table[table.day_type == "all"]
    ax[2].bar(allp.local_hour - .2, allp.fp, width=.4, label="Yanlış dolu (FP)")
    ax[2].bar(allp.local_hour + .2, allp.fn, width=.4, label="Yanlış boş (FN)")
    ax[0].set(title="Hata oranı", xlabel="Yerel saat (Los Angeles)", ylabel="%")
    ax[1].set(title="Saatlik F1: RF ve son saat kuralı", xlabel="Yerel saat", ylabel="F1")
    ax[2].set(title="Hata türleri, tüm günler", xlabel="Yerel saat", ylabel="Adet")
    for a in ax:
        a.set_xticks(range(0, 24, 3))
        a.legend(fontsize=8)
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Caltech test dönemi RF hata analizi")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")


def run(data=None):
    data = data or dataset("acn")
    model = make_model(**MAIN).fit(data["train"]["x"], data["train"]["y"])
    threshold = optimal_threshold(data["val"]["y"], model.predict_proba(data["val"]["x"])[:, 1])
    prob = model.predict_proba(data["test"]["x"])[:, 1]
    overall = evaluate(data["test"]["y"], prob, threshold)
    df = frame(data["test"], prob, threshold)
    return df, overall


def main():
    df, overall = run()
    saved = json.loads(Path("reports/faz2/acn.json").read_text())["metrics"]["test"]["rf"]
    same = all(overall[k] == saved[k] for k in ("tn", "fp", "fn", "tp"))
    print("Karışıklık matrisi:", {k: overall[k] for k in ("tn", "fp", "fn", "tp")}, "| acn.json ile aynı:", same)
    table = hourly(df)
    table.to_csv(CSV, index=False, float_format="%.6f")
    ex = examples(df)
    ex.to_csv(EXAMPLES, sep="\t", index=False)
    plot(table)
    print("RF ile son saat kuralının aynı karar verdiği satır oranı:", round(float((df.pred == df.persistence).mean()), 5))
    print("Yanlış boşların son saati boş olan payı:", round(float(df[(df.y == 1) & (df.pred == 0)].lag1.eq(0).mean()), 4),
          "| yanlış doluların son saati dolu olan payı:", round(float(df[(df.y == 0) & (df.pred == 1)].lag1.eq(1).mean()), 4))
    best, worst = extremes(table)
    print("En iyi saat:", best, "| en kötü saat:", worst)
    for day_type, part in df.groupby("day_type"):
        print(day_type, {k: round(v, 4) for k, v in summarize(part).items()})
    print(ex.to_string(index=False))


if __name__ == "__main__":
    main()
