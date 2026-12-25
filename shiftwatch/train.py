"""Run with python -m shiftwatch.train from the repository root."""

import json

import numpy as np

from .data import WINDOW, simulate, windows
from .model import ARTIFACT, Model, features

BUDGET = 5


def split(readings, events, start, stop):
    # Discard the warm-up rows of each partition to prevent shared windows.
    return features(windows(readings[start:stop])), events[start + WINDOW - 1:stop]


def evaluate(scores, labels, budget=BUDGET):
    order = np.argsort(-scores, axis=1, kind="stable")
    hits = np.take_along_axis(labels, order[:, :budget], axis=1).sum()
    return {
        "hits": int(hits),
        "recall": float(hits / labels.sum()) if labels.any() else 0.0,
        "precision": float(hits / (len(labels) * budget)),
    }


def train():
    readings, events = simulate()
    x, y = split(readings, events, 0, 360)
    val, val_y = split(readings, events, 360, 480)
    test, test_y = split(readings, events, 480, 600)
    trials = []
    for penalty in (0.1, 10, 100, 1000):
        model = Model.fit(x.reshape(-1, x.shape[-1]), y.ravel(), penalty)
        prob = model.predict(val)
        loss = -np.mean(np.where(val_y, np.log(prob), np.log1p(-prob)))
        trials.append((float(loss), penalty, model))
    _, penalty, best = min(trials, key=lambda trial: trial[0])
    best.save()
    scores = best.predict(test)
    report = {
        "validation_log_loss": {str(p): loss for loss, p, _ in trials},
        "selected_penalty": penalty,
        "test_shifts": len(test_y),
        "failures": int(test_y.sum()),
        "budget": BUDGET,
        "vibration": evaluate(test[..., 0], test_y),
        "heat_residual": evaluate(test[..., 4], test_y),
        "logistic": evaluate(scores, test_y),
        "brier": float(np.mean((scores - test_y) ** 2)),
    }
    output = json.dumps(report, indent=2)
    ARTIFACT.with_name("metrics.json").write_text(output)
    print(output)


if __name__ == "__main__":
    train()
