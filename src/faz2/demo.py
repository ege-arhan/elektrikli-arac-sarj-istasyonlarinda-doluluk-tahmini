"""Kayıtlı modellerle geçmiş test saatlerinde gerçek çıkarım ve doğrulama."""
import argparse
import json

import joblib
import numpy as np
import torch

from .data import dataset
from .network import BiLSTM
from .train import OUT, predict


def examples(name, cache, results):
    y = cache["y"].ravel()
    prev = cache["persistence"].ravel()
    pred = cache["hybrid"].ravel()
    if name == "acn":
        label = pred >= results["hybrid"]["threshold"]
        for success in (True, False):
            for target in (1, 0):
                candidates = (prev != y) & (y == target) & ((label == y) == success)
                if candidates.any():
                    yield int(np.flatnonzero(candidates)[0])
    else:
        delta = np.abs(y - prev) - np.abs(y - pred)
        yield int(delta.argmax())
        yield int(delta.argmin())


def show(name, row=None):
    # Yalnız kendi eğitiminizin ürettiği güvenilir yerel joblib dosyasını kullanın.
    saved = joblib.load(OUT / f"{name}.joblib")
    model = BiLSTM()
    model.load_state_dict(torch.load(OUT / f"{name}.pt", map_location="cpu", weights_only=True))
    results = json.loads((OUT / f"{name}.json").read_text())["metrics"]["test"]
    d = dataset(name)["test"]
    with np.load(OUT / f"{name}_test.npz") as cache:
        rows = [row] if row is not None else list(examples(name, cache, results))
        if not rows or min(rows) < 0 or max(rows) >= len(d["y"]):
            raise ValueError(f"Test satır aralığı 0–{len(d['y']) - 1}")
        np.testing.assert_array_equal(d["hour"], cache["hour"])
        np.testing.assert_array_equal(d["id"], cache["id"])
        np.testing.assert_array_equal(d["y"], cache["y"].ravel())
        batch = {k: d[k][rows] for k in ("seq", "x", "y")}
        scores = predict(name, batch, saved["models"], model, saved["scale"])
        for key, score in scores.items():
            np.testing.assert_allclose(score, cache[key].ravel()[rows], atol=1e-5)
        for i, n in enumerate(rows):
            t, u = divmod(n, len(d["id"]))
            print(f"\n{n} | {d['hour'][t]} | {d['id'][u]} | gerçek {d['y'][n]:.5f}")
            for key, values in scores.items():
                suffix = ""
                if name == "acn":
                    threshold = results[key]["threshold"]
                    suffix = f"   eşik {threshold:.5f}   karar {int(values[i] >= threshold)}"
                print(f"  {key:12} {values[i]:.5f}{suffix}")
    print("\nYeni tahminler kayıtlı test çıktılarıyla uyumlu.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["acn", "urban", "norway"], default="acn")
    parser.add_argument("--row", type=int, help="Sıfır tabanlı test satırı")
    args = parser.parse_args()
    show(args.dataset, args.row)
