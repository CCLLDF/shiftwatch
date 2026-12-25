"""One observation per machine per shift, ordered oldest to newest."""

import numpy as np

SENSORS = ("vibration_mm_s", "temperature_c", "load_pct")
WINDOW = 8


def simulate(shifts=600, fleet=100, seed=42):
    """Simulate wear, unplanned failures and preventive maintenance."""
    rng = np.random.default_rng(seed)
    wear = rng.uniform(0, 0.9, fleet)
    offset = rng.normal(0, 0.45, fleet)
    readings = np.empty((shifts, fleet, len(SENSORS)))
    failures = np.empty((shifts, fleet), dtype=bool)

    for t in range(shifts):
        load = np.clip(rng.normal(65 + 10 * np.sin(t / 5), 15, fleet), 10, 100)
        vibration = 1.5 + offset + 3 * wear**2 + 0.012 * load
        temperature = 28 + 0.4 * load + 18 * wear
        readings[t] = np.column_stack((
            np.maximum(0, vibration + rng.normal(0, 0.45, fleet)),
            temperature + rng.normal(0, 4, fleet),
            load,
        ))
        # The event occurs after the snapshot. Repairs affect the next reading.
        log_odds = -10 + 9 * wear + 0.035 * (load - 60)
        failures[t] = rng.random(fleet) < 1 / (1 + np.exp(-log_odds))
        serviced = (wear > 0.8) & (rng.random(fleet) < 0.08)
        wear += rng.gamma(2, 0.009, fleet) * (load / 65)
        wear[failures[t] | serviced] = 0
    return readings, failures


def windows(readings):
    """Return [shift, machine, history, sensor] views aligned to window end."""
    view = np.lib.stride_tricks.sliding_window_view(readings, WINDOW, axis=0)
    return view.swapaxes(-1, -2)
