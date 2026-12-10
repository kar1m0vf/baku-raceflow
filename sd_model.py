"""Aggregate queues over an operational peak. Time in minutes."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Config:
    service: float
    demand: float = 84
    initial_open: float = 6
    reserve: float = 4
    handling_min: float = 0.75
    sensing_min: float = 3
    opening_min: float = 6
    pressure_cap: float = 6
    event_min: float = 20


def equilibrium(cfg):
    if cfg.demand > cfg.initial_open * cfg.service:
        raise ValueError("base flow exceeds baseline capacity")
    return np.array([cfg.demand * cfg.handling_min, cfg.initial_open, 1.0, 0., 0.])


def flow(state, cfg, policy, time, arrivals):
    people, gates, signal, *_ = state
    pressure = people / (84 * cfg.handling_min)
    perceived = min(pressure, cfg.pressure_cap)
    capacity = gates * cfg.service / (1 + 0.075 * max(0., perceived - 1))
    completed = min(max(0., people) / cfg.handling_min, capacity)
    if policy == "reactive":
        extra = min(cfg.reserve, 3 * max(0., signal - 1))
    elif policy == "planned":
        extra = cfg.reserve if time >= cfg.event_min - 10 else 0.
    else:
        extra = 0.
    return np.array([
        arrivals - completed,
        (cfg.initial_open + extra - gates) / cfg.opening_min,
        (perceived - signal) / cfg.sensing_min,
        arrivals,
        completed,
    ])


def run(cfg, policy, *, shock=0.5, horizon=100, step=0.125, start=None):
    """Explicit RK4 with piecewise constant inputs within each split step."""
    if policy not in {"fixed", "planned", "reactive"} or step <= 0 or horizon <= 0 or shock < -1:
        raise ValueError("invalid experiment")
    times = np.arange(round(horizon / step) + 1) * step
    if not np.isclose(times[-1], horizon):
        raise ValueError("step must divide horizon")
    for boundary in (cfg.event_min, cfg.event_min - 10):
        if 0 < boundary < horizon and not np.isclose(boundary / step, round(boundary / step)):
            raise ValueError("step must align with intervention boundaries")
    states = np.empty((len(times), 5))
    states[0] = equilibrium(cfg) if start is None else start
    for i, time in enumerate(times[:-1]):
        midpoint = time + step / 2
        arrivals = cfg.demand * (1 + shock if midpoint >= cfg.event_min else 1)
        state = states[i]
        k1 = flow(state, cfg, policy, midpoint, arrivals)
        k2 = flow(state + step * k1 / 2, cfg, policy, midpoint, arrivals)
        k3 = flow(state + step * k2 / 2, cfg, policy, midpoint, arrivals)
        k4 = flow(state + step * k3, cfg, policy, midpoint, arrivals)
        states[i + 1] = state + step * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    return times, states
