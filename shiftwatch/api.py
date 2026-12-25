"""Local JSON service. Run with python -m shiftwatch.api."""

import json
import math
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from .data import SENSORS, WINDOW
from .model import FEATURES, Model, features


def rank(payload, model):
    if not isinstance(payload, dict):
        raise ValueError("Expected a JSON object")
    machines = payload.get("machines")
    budget = payload.get("budget")
    if not isinstance(machines, list) or not 1 <= len(machines) <= 500:
        raise ValueError("Provide 1 to 500 machines")
    if type(budget) is not int or not 1 <= budget <= len(machines):
        raise ValueError("Budget must be an integer between 1 and fleet size")

    ids = set()
    histories = []
    for item in machines:
        if not isinstance(item, dict):
            raise ValueError("Invalid machine")
        name = item.get("id")
        if not isinstance(name, str) or not name.strip() or name in ids:
            raise ValueError("Machine IDs must be unique nonempty strings")
        ids.add(name)
        rows = item.get("history")
        if not isinstance(rows, list) or len(rows) != WINDOW:
            raise ValueError(f"Expected {WINDOW} readings per machine")
        for row in rows:
            if not isinstance(row, list) or len(row) != len(SENSORS):
                raise ValueError(f"Expected {SENSORS}")
            if any(type(v) not in (int, float) or not math.isfinite(v) for v in row):
                raise ValueError("Readings must be finite numbers")
            if not (0 <= row[0] <= 100 and -50 <= row[1] <= 200 and 0 <= row[2] <= 100):
                raise ValueError("Reading outside supported range")
        histories.append(rows)

    x = features(np.asarray(histories, dtype=float))
    scores = model.predict(x)
    terms = model.contributions(x)
    result = []
    for i in np.argsort(-scores, kind="stable")[:budget]:
        result.append({
            "id": machines[i]["id"],
            "risk": float(scores[i]),
            "log_odds_contributions": dict(zip(FEATURES, terms[i].tolist())),
        })
    return {"inspections": result}


class Handler(BaseHTTPRequestHandler):
    def respond(self, status, body):
        content = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        if self.path == "/health":
            self.respond(200, {"status": "ready"})
        else:
            self.respond(404, {"error": "Unknown endpoint"})

    def do_POST(self):
        if self.path != "/rank":
            return self.respond(404, {"error": "Unknown endpoint"})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 1_000_000:
                raise ValueError("Expected 1 to 1000000 bytes")
            payload = json.loads(self.rfile.read(size))
            result = rank(payload, self.server.model)
        except (ValueError, OverflowError, RecursionError) as error:
            return self.respond(400, {"error": str(error)})
        self.respond(200, result)


def service(model, port=8000):
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.model = model
    return server


if __name__ == "__main__":
    with service(Model.load()) as server:
        print("Listening on http://127.0.0.1:8000")
        server.serve_forever()
