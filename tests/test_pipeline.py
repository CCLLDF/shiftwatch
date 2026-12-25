import json
import tempfile
from io import BytesIO
from types import SimpleNamespace
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from shiftwatch.api import Handler, rank
from shiftwatch.data import WINDOW, simulate
from shiftwatch.model import Model, features
from shiftwatch.train import evaluate, split


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        readings, labels = simulate(120, 60)
        x, y = split(readings, labels, 0, 120)
        cls.model = Model.fit(x.reshape(-1, x.shape[-1]), y.ravel(), 10)
        cls.sample = json.loads(Path("examples/request.json").read_text())

    def test_alignment_and_no_future_readings(self):
        data, labels = simulate(30, 4)
        x, y = split(data, labels, 10, 30)
        end = 10 + WINDOW - 1
        np.testing.assert_array_equal(y[0], labels[end])
        np.testing.assert_allclose(x[0], features(data[10:end + 1].swapaxes(0, 1)))
        data[end + 1:] = 0
        np.testing.assert_array_equal(x[0], split(data, labels, 10, 30)[0][0])

    def test_budget_per_shift(self):
        scores = np.array([[0.9, 0.8], [0.2, 0.3]])
        labels = np.array([[True, True], [False, True]])
        self.assertEqual(evaluate(scores, labels, 1),
                         {"hits": 2, "precision": 1, "recall": 2 / 3})

    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.json"
            self.model.save(path)
            self.assertEqual(rank(self.sample, self.model), rank(self.sample, Model.load(path)))

    def test_invalid_input(self):
        for value in (True, 0, 3, 1.5):
            with self.assertRaises(ValueError):
                rank(dict(self.sample, budget=value), self.model)
        for value in (float("nan"), "4", -1, None):
            sample = json.loads(json.dumps(self.sample))
            sample["machines"][0]["history"][0][0] = value
            with self.assertRaises(ValueError):
                rank(sample, self.model)

    def test_http(self):
        def request(method, path, body=b""):
            socket = Mock()
            headers = f"{method} {path} HTTP/1.0\r\nContent-Length: {len(body)}\r\n\r\n"
            socket.makefile.return_value = BytesIO(headers.encode() + body)
            Handler(socket, ("127.0.0.1", 1234), SimpleNamespace(model=self.model))
            raw = b"".join(call.args[0] for call in socket.sendall.call_args_list)
            head, content = raw.split(b"\r\n\r\n")
            return int(head.split()[1]), json.loads(content)

        self.assertEqual(request("GET", "/health"), (200, {"status": "ready"}))
        status, response = request("POST", "/rank", json.dumps(self.sample).encode())
        self.assertEqual(status, 200)
        self.assertEqual(response["inspections"][0]["id"], "M-017")
        self.assertEqual(request("POST", "/rank", b"{}")[0], 400)
