"""Extreme conditions and independent flow accounting."""

from dataclasses import replace

import numpy as np

from sd_experiments import configuration
from sd_model import equilibrium, run


def main():
    cfg = configuration()
    eq = equilibrium(cfg)
    t, zero = run(replace(cfg, demand=0), "fixed", shock=0, start=eq)
    assert zero[-1,0] < 1e-8 and zero.min() >= -1e-10 and zero[-1,1] > 0
    print(f"E1 PASS: zero arrivals, residual Q={zero[-1,0]:.3e}")
    _, closed = run(replace(cfg, initial_open=0), "fixed", shock=0, start=np.zeros(5))
    assert np.allclose(closed[:,0],cfg.demand*t) and np.allclose(closed[:,4],0)
    print(f"E2 PASS: zero gates, Q={closed[-1,0]:.2f}, completed=0")
    _, heavy = run(cfg,"reactive",shock=99)
    assert heavy[-1,0] > cfg.pressure_cap*eq[0] and heavy[-1,2] > cfg.pressure_cap-1e-5
    print(f"E3 PASS: demand x100, pressure clipped at {cfg.pressure_cap}, gates={heavy[-1,1]:.4f}")
    _, step = run(cfg,"fixed",shock=.01)
    _, finer = run(cfg,"fixed",shock=.01,step=.0625)
    expected=1.01*eq[0]
    assert np.isclose(step[-1,0],expected) and np.isclose(step[-1,0],finer[-1,0])
    print(f"E4 PASS: +1% retained, Q={step[-1,0]:.4f}, expected={expected:.4f}")


if __name__ == "__main__":
    main()
