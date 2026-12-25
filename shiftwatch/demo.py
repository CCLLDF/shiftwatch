"""Build a self-contained report from the held-out partition."""

import json
from pathlib import Path

import numpy as np

from .data import simulate
from .model import Model
from .train import split


def build():
    x, labels = split(*simulate(), 480, 600)
    scores = Model.load().predict(x)
    vibration = x[..., 0]
    data = {"total": int(labels.sum()), "shifts": len(labels)}
    for name, values in (("model", scores), ("baseline", vibration)):
        order = np.argsort(-values, axis=1, kind="stable")
        hits = np.take_along_axis(labels, order, axis=1).sum(axis=0)
        data[name] = hits.cumsum().tolist()

    template = Path(__file__).with_name("template.html").read_text(encoding="utf8")
    Path("demo.html").write_text(template.replace("__RESULTS__", json.dumps(data)), encoding="utf8")


if __name__ == "__main__":
    build()
