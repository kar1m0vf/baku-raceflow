"""Run the fixed, early and delayed reserve policies."""

import csv
from pathlib import Path

import numpy as np

from des_model import load_inputs
from sd_model import Config, equilibrium, run


OUTPUT = Path(__file__).resolve().parent / "experiments/lw7"


def configuration():
    gate = load_inputs()["gate_gamma"]
    return Config(1 / (gate["shape"] * gate["scale_min"]))


def main():
    cfg = configuration()
    eq = equilibrium(cfg)
    print(f"Equilibrium Q={eq[0]:.2f}, open={eq[1]:.2f}, signal={eq[2]:.2f}, L/lambda={eq[0]/cfg.demand:.3f} min")
    rows = []
    for label, policy, shock in (
        ("baseline", "fixed", 0), ("fixed", "fixed", .5),
        ("planned", "planned", .5), ("reactive", "reactive", .5),
    ):
        times, x = run(cfg, policy, shock=shock)
        _, finer = run(cfg, policy, shock=shock, step=.0625)
        residual = max(abs(x[:, 0] - x[0, 0] - x[:, 3] + x[:, 4]))
        relative = max(abs(x[-1, :3] - finer[-1, :3]) / np.maximum(abs(finer[-1, :3]), 1))
        extra = np.trapezoid(x[:, 1] - cfg.initial_open, times)
        peak = np.argmax(x[:, 0])
        after = times >= cfg.event_min
        needed = cfg.demand * (1 + shock) / cfg.service
        opened = times[(x[:, 1] >= cfg.initial_open + .5) & after]
        lag = f"{opened[0]-cfg.event_min:.2f}" if len(opened) else "—"
        print(f"{label:8} peak={x[peak,0]:.2f}@{times[peak]:.2f} end={x[-1,0]:.2f} "
              f"peak_open={max(x[:,1]):.2f} extra_gate_min={extra:.2f} "
              f"lag={lag} overshoot={max(0.,max(x[after,1])-max(cfg.initial_open,needed)):.2f} "
              f"cap={bool(max(x[:,0]) >= cfg.pressure_cap*eq[0])} "
              f"balance={residual:.2e} step_error={relative:.4%}")
        assert relative < .01 and residual < 1e-6
        rows.extend((label, t, *values) for t, values in zip(times[::8], x[::8], strict=True))
    with (OUTPUT / "sd_series.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("policy", "minute", "people", "open_gates", "signal", "arrivals", "completed"))
        writer.writerows(rows)


if __name__ == "__main__":
    main()
