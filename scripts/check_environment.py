"""Reproduce the five environment checks in §0.4 of the course handout."""

import sys
from pathlib import Path


def main() -> None:
    if sys.version_info < (3, 10):
        raise SystemExit(f"Python 3.10 or newer is required, found {sys.version}")
    print(f"OK  python {sys.version.split()[0]}")

    import numpy as np

    rng = np.random.default_rng(seed=12345)
    sample = rng.exponential(scale=2.0, size=100_000)
    mean = f"{sample.mean():.4f}"
    if mean != "1.9954":
        raise SystemExit(f"NumPy control value: expected 1.9954, got {mean}")
    print(f"OK  numpy {np.__version__}, sample mean = {mean}")

    import scipy
    from scipy import stats

    location, scale = stats.expon.fit(sample, floc=0)
    if location != 0 or f"{scale:.4f}" != "1.9954":
        raise SystemExit(f"SciPy control fit: expected (0, 1.9954), got ({location}, {scale})")
    print(f"OK  scipy {scipy.__version__}, fitted scale = {scale:.4f}")

    import simpy

    def clock(env: simpy.Environment):
        yield env.timeout(5)
        yield env.timeout(7)

    env = simpy.Environment()
    env.process(clock(env))
    env.run()
    if env.now != 12:
        raise SystemExit(f"SimPy control clock: expected 12, got {env.now}")
    print(f"OK  simpy {simpy.__version__}, final clock = {env.now}")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    project_root = Path(__file__).resolve().parents[1]
    output = Path("experiments/runs/install_check.png")
    destination = project_root / output
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots()
    axes.hist(sample, bins=40, color="#176B69")
    axes.set(xlabel="Sample value", ylabel="Frequency", title="Environment check")
    figure.savefig(destination, dpi=120)
    plt.close(figure)
    if not destination.stat().st_size:
        raise SystemExit("Matplotlib created an empty image")
    print(f"OK  matplotlib {matplotlib.__version__}, wrote {output.as_posix()}")


if __name__ == "__main__":
    main()
