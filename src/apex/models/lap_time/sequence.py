"""Small CPU-friendly sequence models (LSTM, GRU, TCN, Transformer) for next-lap forecasting.

Input: window of the last k clean laps (features in ``SEQ_FEATURES``); output: next-lap delta to the
3-lap reference. Models are deliberately small (hidden 32) - the dataset is ~10^4-10^5 windows.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def _torch() -> Any:
    import torch

    torch.set_num_threads(4)
    return torch


def build_model(kind: str, n_features: int, hidden: int = 32) -> Any:
    torch = _torch()
    nn = torch.nn

    class RNNHead(nn.Module):
        def __init__(self, cell: str) -> None:
            super().__init__()
            rnn_cls = nn.LSTM if cell == "lstm" else nn.GRU
            self.rnn = rnn_cls(n_features, hidden, batch_first=True)
            self.head = nn.Sequential(nn.Linear(hidden, 16), nn.ReLU(), nn.Linear(16, 1))

        def forward(self, x: Any) -> Any:
            out, _ = self.rnn(x)
            return self.head(out[:, -1]).squeeze(-1)

    class TCN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv1d(n_features, hidden, 2, dilation=1, padding=1), nn.ReLU(),
                nn.Conv1d(hidden, hidden, 2, dilation=2, padding=2), nn.ReLU(),
            )
            self.head = nn.Linear(hidden, 1)

        def forward(self, x: Any) -> Any:
            h = self.net(x.transpose(1, 2))  # causal-ish: take the last time step
            return self.head(h[:, :, -1]).squeeze(-1)

    class TinyTransformer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.inp = nn.Linear(n_features, hidden)
            self.pos = nn.Parameter(torch.zeros(1, 16, hidden))
            layer = nn.TransformerEncoderLayer(hidden, nhead=4, dim_feedforward=64, dropout=0.1, batch_first=True)
            self.enc = nn.TransformerEncoder(layer, num_layers=2)
            self.head = nn.Linear(hidden, 1)

        def forward(self, x: Any) -> Any:
            h = self.inp(x) + self.pos[:, : x.shape[1]]
            return self.head(self.enc(h)[:, -1]).squeeze(-1)

    if kind in ("lstm", "gru"):
        return RNNHead(kind)
    if kind == "tcn":
        return TCN()
    if kind == "transformer":
        return TinyTransformer()
    raise ValueError(kind)


def train_sequence_model(kind: str, X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, y_va: np.ndarray,
                         seed: int = 42, max_epochs: int = 25, batch_size: int = 256, patience: int = 4,
                         lr: float = 2e-3) -> tuple[Any, dict[str, Any]]:
    """Train with Huber loss and early stopping on validation MAE. Returns (model, history)."""
    torch = _torch()
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build_model(kind, X_tr.shape[2])
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    loss_fn = torch.nn.HuberLoss(delta=1.0)
    Xt, yt = torch.from_numpy(X_tr), torch.from_numpy(y_tr)
    Xv, yv = torch.from_numpy(X_va), torch.from_numpy(y_va)
    best, best_state, bad, hist = float("inf"), None, 0, []
    gen = torch.Generator().manual_seed(seed)
    for epoch in range(max_epochs):
        model.train()
        perm = torch.randperm(len(Xt), generator=gen)
        tot = 0.0
        for k in range(0, len(Xt), batch_size):
            idx = perm[k:k + batch_size]
            opt.zero_grad()
            loss = loss_fn(model(Xt[idx]), yt[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss.detach()) * len(idx)
        model.eval()
        with torch.no_grad():
            val_mae = float(torch.mean(torch.abs(model(Xv) - yv))) if len(Xv) else float("nan")
        hist.append({"epoch": epoch + 1, "train_loss": tot / max(len(Xt), 1), "val_mae": val_mae})
        if val_mae < best - 1e-4:
            best, bad = val_mae, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, {"history": hist, "best_val_mae": best, "epochs": len(hist)}


def predict_sequence(model: Any, X: np.ndarray) -> np.ndarray:
    torch = _torch()
    model.eval()
    with torch.no_grad():
        out = [model(torch.from_numpy(X[k:k + 4096])).numpy() for k in range(0, len(X), 4096)]
    return np.concatenate(out) if out else np.zeros(0)
