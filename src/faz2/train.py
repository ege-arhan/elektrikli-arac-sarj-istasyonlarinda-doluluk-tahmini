"""Tüm Faz 2 deneyleri. Proje kökünde python -m src.faz2.train."""
import argparse
import json
from pathlib import Path
import platform
import time

import joblib
import numpy as np
import sklearn
from sklearn import metrics
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch
import xgboost as xgb

from . import network
from .data import dataset, FEATURES

OUT = Path("reports/faz2")
SEED = 42


def optimal_threshold(y, p):
    precision, recall, thresholds = metrics.precision_recall_curve(y, p)
    f = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[np.argmax(f[:-1])])


def evaluate(y, p, threshold):
    if threshold is None:
        return dict(mae=float(metrics.mean_absolute_error(y, p)),
                    rmse=float(metrics.root_mean_squared_error(y, p)),
                    r2=float(metrics.r2_score(y, p)))
    labels = p >= threshold
    tn, fp, fn, tp = metrics.confusion_matrix(y, labels, labels=[0, 1]).ravel()
    return dict(accuracy=float(metrics.accuracy_score(y, labels)),
                f1=float(metrics.f1_score(y, labels)), precision=float(metrics.precision_score(y, labels)),
                recall=float(metrics.recall_score(y, labels)), brier=float(metrics.brier_score_loss(y, p)),
                threshold=threshold, tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))


def predict(name, data, trees, model, scale):
    binary = name == "acn"
    scores = {"persistence": data["x"][:, 0], "prev_week": data["x"][:, 4]}
    for key, fitted in trees.items():
        scores[key] = (fitted.predict_proba(data["x"])[:, 1] if binary
                       else fitted.predict(data["x"]))
    logits = network.infer(model, network.tensors(data, scale))
    scores["bilstm"] = (logits.sigmoid() if binary else logits).numpy()
    for k, v in scores.items():
        if not np.isfinite(v).all():
            raise ValueError(f"Geçersiz tahmin: {k}")
        scores[k] = np.clip(v, 0, None if name == "norway" else 1)
    scores["hybrid"] = (scores["xgb"] + scores["bilstm"]) / 2
    return scores


def run(name):
    start = time.monotonic()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    print(name, flush=True)
    data = dataset(name)
    tr, val = data["train"], data["val"]
    binary = name == "acn"
    batch = 256 if name == "norway" else 2048
    trees = dict(
        linear=make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)
                             if binary else LinearRegression()),
        rf=(RandomForestClassifier if binary else RandomForestRegressor)(
            n_estimators=60, max_depth=12, min_samples_leaf=20, max_samples=.3,
            max_features="sqrt", n_jobs=6, random_state=SEED),
        xgb=(xgb.XGBClassifier if binary else xgb.XGBRegressor)(
            n_estimators=120, max_depth=5, learning_rate=.08, subsample=.85, colsample_bytree=.9,
            tree_method="hist", n_jobs=6, random_state=SEED)
    )
    for key, estimator in trees.items():
        estimator.fit(tr["x"], tr["y"])
        print(key, round(time.monotonic()-start, 1), flush=True)
    model, scale, history = network.fit(tr, val, binary, batch)
    joblib.dump(dict(models=trees, scale=scale), OUT / f"{name}.joblib", compress=3)
    torch.save(model.state_dict(), OUT / f"{name}.pt")
    result = dict(seed=SEED, features=FEATURES, batch=batch, history=history,
                  best_epoch=min(history, key=lambda h: h["val"])["epoch"],
                  versions=dict(python=platform.python_version(), torch=torch.__version__,
                                sklearn=sklearn.__version__, xgboost=xgb.__version__, numpy=np.__version__),
                  splits={}, metrics={})
    for key, d in data.items():
        y = d["y"]
        result["splits"][key] = dict(n=len(y), positive=int((y > 0).sum()), mean=float(y.mean(dtype=float)),
                                    start=d["hour"][0], end=d["hour"][-1], units=len(d["id"]))
    thresholds = {}
    for key in ("val", "test"):
        d = data[key]
        scores = predict(name, d, trees, model, scale)
        result["metrics"][key] = {}
        for label, pred in scores.items():
            if key == "val":
                thresholds[label] = optimal_threshold(d["y"], pred) if binary else None
                if label in ("persistence", "prev_week") and binary:
                    thresholds[label] = .5
            result["metrics"][key][label] = evaluate(d["y"], pred, thresholds[label])
        shape = (len(d["hour"]), len(d["id"]))
        np.savez_compressed(OUT / f"{name}_{key}.npz", hour=d["hour"], id=d["id"],
                            y=d["y"].reshape(shape), **{k: v.reshape(shape) for k, v in scores.items()})
    result["seconds"] = time.monotonic() - start
    (OUT / f"{name}.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(result["metrics"]["test"], result["seconds"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=["acn", "urban", "norway"],
                        default=["acn", "urban", "norway"])
    args = parser.parse_args()
    torch.set_num_threads(3)
    OUT.mkdir(exist_ok=True, parents=True)
    for name in args.datasets:
        run(name)


if __name__ == "__main__":
    main()
