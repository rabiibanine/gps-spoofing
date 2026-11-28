"""Training loop for the LSTM detectors."""

import copy
import time

import numpy as np
import torch
from torch import nn

from gps_spoofing.config import TrainConfig
from gps_spoofing.models import LSTMDetector


def build_batch(runs: list, key: str, mask_below_m: float):
    """Stack several runs into tensors. Shorter runs are padded and the padding is masked."""
    B = len(runs)
    T = max(len(r["label"]) for r in runs)
    F = runs[0][key].shape[1]
    X = np.zeros((B, T, F), dtype=np.float32)
    Y = np.zeros((B, T), dtype=np.float32)
    M = np.zeros((B, T), dtype=np.float32)
    for i, r in enumerate(runs):
        n = len(r["label"])
        X[i, :n] = r[key]
        Y[i, :n] = r["label"]
        m = np.ones(n, dtype=np.float32)
        if mask_below_m > 0:  # attack is on, but the lie is still too small to see
            m[(r["label"] == 1) & (r["offset"] < mask_below_m)] = 0.0
        M[i, :n] = m
    return torch.from_numpy(X), torch.from_numpy(Y), torch.from_numpy(M)


def masked_bce(logits, y, mask):
    """Binary cross-entropy averaged only over the steps where mask = 1."""
    per_step = nn.functional.binary_cross_entropy_with_logits(
        logits, y, reduction="none"
    )
    return (per_step * mask).sum() / mask.sum()


@torch.no_grad()
def average_loss(model, runs, tcfg, batch_size=32):
    model.eval()
    total, count = 0.0, 0.0
    for i in range(0, len(runs), batch_size):
        X, Y, M = build_batch(
            runs[i : i + batch_size], tcfg.features, tcfg.mask_below_m
        )
        per_step = nn.functional.binary_cross_entropy_with_logits(
            model(X), Y, reduction="none"
        )
        total += float((per_step * M).sum())
        count += float(M.sum())
    return total / count


def train_model(split: dict, tcfg: TrainConfig):
    torch.manual_seed(tcfg.seed)
    rng = np.random.default_rng(tcfg.seed)
    n_features = split["train"][0][tcfg.features].shape[1]
    model = LSTMDetector(n_features, tcfg.hidden)
    optimizer = torch.optim.Adam(model.parameters(), lr=tcfg.lr)

    best_val, best_state, bad_epochs = float("inf"), None, 0
    history = []
    train_runs = split["train"]
    for epoch in range(1, tcfg.max_epochs + 1):
        t0 = time.time()
        model.train()
        order = rng.permutation(len(train_runs))
        losses = []
        for i in range(0, len(order), tcfg.batch_size):
            batch = [train_runs[j] for j in order[i : i + tcfg.batch_size]]
            X, Y, M = build_batch(batch, tcfg.features, tcfg.mask_below_m)
            optimizer.zero_grad()  # forget the previous slopes
            loss = masked_bce(model(X), Y, M)  # guess, then score against the labels
            loss.backward()  # slope of the loss for every weight
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # avoid huge steps
            optimizer.step()  # move every weight against its slope
            losses.append(loss.item())
        train_loss = float(np.mean(losses))
        val_loss = average_loss(model, split["val"], tcfg)
        history.append((train_loss, val_loss))
        marker = ""
        if val_loss < best_val:
            best_val, best_state, bad_epochs = (
                val_loss,
                copy.deepcopy(model.state_dict()),
                0,
            )
            marker = "  <- best so far"
        else:
            bad_epochs += 1
        print(
            f"epoch {epoch:>2}  train loss {train_loss:.4f}  val loss {val_loss:.4f}  "
            f"({time.time() - t0:.0f}s){marker}"
        )
        if bad_epochs >= tcfg.patience:
            print(
                f"validation loss has not improved for {tcfg.patience} epochs: stopping"
            )
            break
    model.load_state_dict(best_state)
    return model, history


@torch.no_grad()
def predict_logits(model, run: dict, key: str) -> np.ndarray:
    """Run the trained model over one run. Returns one logit per time step."""
    model.eval()
    x = torch.from_numpy(run[key].astype(np.float32)).unsqueeze(0)
    return model(x)[0].numpy()
