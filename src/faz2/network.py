"""BiLSTM yalnız geçmiş pencereyi iki yönde işler."""
from copy import deepcopy

import numpy as np
import torch
from torch import nn

from .data import FEATURES


class BiLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.LSTM(1, 8, bidirectional=True, batch_first=True)
        self.head = nn.Sequential(nn.Linear(16 + len(FEATURES), 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, seq, x):
        _, (h, _) = self.encoder(seq.unsqueeze(-1))
        return self.head(torch.cat([h[0], h[1], x], 1)).squeeze(1)


def tensors(data, scale):
    return (torch.from_numpy((data["seq"] - scale["mean"]) / scale["sd"]),
            torch.from_numpy((data["x"] - scale["center"]) / scale["spread"]),
            torch.from_numpy(data["y"]))


@torch.no_grad()
def infer(model, batch):
    model.eval()
    seq, x, _ = batch
    return torch.cat([model(s, a) for s, a in zip(seq.split(4096), x.split(4096))])


def fit(train, val, binary, batch):
    x, y = train["x"], train["y"]
    scale = dict(mean=float(y.mean()), sd=float(y.std()), center=x.mean(0, dtype=float).astype("f"),
                 spread=x.std(0, dtype=float).clip(1e-6).astype("f"))
    data, valid = tensors(train, scale), tensors(val, scale)
    model = BiLSTM()
    criterion = nn.BCEWithLogitsLoss() if binary else nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    best = np.inf
    history = []
    for epoch in range(1, 5):
        model.train()
        total = 0.
        for idx in torch.randperm(len(y)).split(batch):
            optimizer.zero_grad()
            loss = criterion(model(data[0][idx], data[1][idx]), data[2][idx])
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)
        score = criterion(infer(model, valid), valid[2]).item()
        history.append(dict(epoch=epoch, train=total / len(y), val=score))
        print(history[-1], flush=True)
        if score < best:
            best = score
            checkpoint = deepcopy(model.state_dict())
    model.load_state_dict(checkpoint)
    return model, scale, history
