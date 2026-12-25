import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .data import SENSORS, WINDOW

FEATURES = (*SENSORS, "mean_vibration", "mean_heat_residual", "vibration_change")
ARTIFACT = Path("artifacts/model.json")


def features(history):
    vibration, temperature, load = np.moveaxis(history, -1, 0)
    return np.stack((
        vibration[..., -1],
        temperature[..., -1],
        load[..., -1],
        vibration.mean(axis=-1),
        (temperature - 0.4 * load).mean(axis=-1),
        vibration[..., -2:].mean(axis=-1) - vibration[..., :2].mean(axis=-1),
    ), axis=-1)


def sigmoid(logits):
    return 1 / (1 + np.exp(-np.clip(logits, -40, 40)))


@dataclass
class Model:
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    bias: float

    @classmethod
    def fit(cls, x, y, penalty):
        """Newton updates for L2 logistic regression with an unpenalized bias."""
        mean = x.mean(axis=0)
        scale = x.std(axis=0)
        scale[scale == 0] = 1
        design = np.column_stack((np.ones(len(x)), (x - mean) / scale))
        beta = np.zeros(design.shape[1])
        regularizer = np.eye(len(beta)) * penalty
        regularizer[0, 0] = 0
        for _ in range(40):
            p = sigmoid(design @ beta)
            gradient = design.T @ (p - y) + regularizer @ beta
            hessian = design.T @ ((p * (1 - p))[:, None] * design) + regularizer
            step = np.linalg.solve(hessian, gradient)
            beta -= step
            if np.linalg.norm(step) < 1e-7:
                return cls(mean, scale, beta[1:], float(beta[0]))
        raise RuntimeError("Logistic regression did not converge")

    def contributions(self, x):
        return (x - self.mean) / self.scale * self.weights

    def predict(self, x):
        return sigmoid(self.bias + self.contributions(x).sum(axis=-1))

    def save(self, path=ARTIFACT):
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(version=1, features=FEATURES, window=WINDOW, **asdict(self))
        path.write_text(json.dumps(payload, default=np.ndarray.tolist, indent=2))

    @classmethod
    def load(cls, path=ARTIFACT):
        data = json.loads(path.read_text())
        if (data["version"], tuple(data["features"]), data["window"]) != (1, FEATURES, WINDOW):
            raise ValueError("Incompatible model schema")
        return cls(*(np.array(data[key]) for key in ("mean", "scale", "weights")), data["bias"])
