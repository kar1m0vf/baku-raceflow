"""Lab 8. Rank the feasible navigation alternatives and test robustness."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import t

from weights import RANDOM_INDEX, calculate, read_matrix


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "experiments/lw8"
DES_RUNS = ROOT / "experiments/lw6/sweep_runs.csv"
ABM_RUNS = ROOT / "experiments/lw7/abm_runs.csv"
BUDGET = 500
CRITERIA = ("spectator_p90", "ordinary_queue_p90", "navigation_cost")
JUDGMENTS = (
    ("G1.1 / G2.1", 1, "Время зрителей и обычных пассажиров равноценно"),
    ("G1.1 / G3.1", 3, "Время зрителей важнее экономии на навигации"),
    ("G2.1 / G3.1", 3, "Время обычных пассажиров важнее экономии на навигации"),
)
# Cost ranges are scenario bounds, in AZN per event, not confidence intervals.
OPTIONS = (
    ("A0", "A", 3, 0, (0, 0)),
    ("A1", "A", 4, 0, (0, 0)),
    ("A2", "B", 3, 120, (60, 240)),
    ("A3", "B", 4, 120, (60, 240)),
    ("A4", "C", 4, 340, (180, 500)),
    ("A5", "ABM", 3, 290, (150, 450)),
)


def observations(des_runs=DES_RUNS, abm_runs=ABM_RUNS):
    data = {key: {} for key, *_ in OPTIONS}
    des = {(rule, count): key for key, rule, count, *_ in OPTIONS if rule != "ABM"}
    with des_runs.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            key = des.get((row["strategy"], int(row["gates_per_station"])))
            if row["profile"] == "mean" and key is not None:
                data[key][int(row["seed"])] = [float(row[col]) for col in
                    ("viewer_p90_min", "ordinary_p90_min", "viewer_coverage_pct")]
    with abm_runs.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["config"] == "refresh=.5":
                data["A5"][int(row["seed"])] = [float(row[col]) for col in
                    ("viewer_p90", "ordinary_p90", "coverage_pct")]
    if any(len(data[key]) < 20 for key, *_ in OPTIONS):
        raise ValueError("need at least twenty input replications per alternative")
    return data


def normalised(matrix, method, budget=BUDGET):
    """Return criterion contributions before multiplying by the weights."""
    if method == "ahp":
        # G3.1 counts incremental cost, so zero is a real value. The fixed
        # budget anchors a positive, decreasing cost utility even at zero.
        raw = np.concatenate((1 / matrix[..., :2], 1 / (1 + matrix[..., 2:] / budget)), axis=-1)
        return raw / raw.sum(axis=-2, keepdims=True)
    if method == "topsis":
        denom = np.linalg.norm(matrix, axis=-2, keepdims=True)
        return np.divide(matrix, denom, out=np.zeros_like(matrix), where=denom != 0)
    low = matrix.min(axis=-2, keepdims=True)
    spread = matrix.max(axis=-2, keepdims=True) - low
    scaled = np.divide(matrix - low, spread, out=np.zeros_like(matrix), where=spread != 0)
    return scaled


def scores(matrix, weights, method):
    mode = method.split("_")[0]
    matrix_scale = "minmax" if method.endswith("_minmax") else mode
    base = normalised(matrix, matrix_scale)
    if mode == "ahp":
        if matrix_scale == "minmax":
            util = 1 - base
            base = util / util.sum(axis=-2, keepdims=True)
        return np.sum(base * weights, axis=-1)
    _, _, d_good, d_bad = distances(base, weights)
    return np.divide(d_bad, d_bad + d_good, out=np.full_like(d_bad, .5), where=(d_bad + d_good) != 0)


def distances(base, weights):
    weighted = base * weights
    ideal = weighted.min(axis=-2, keepdims=True)
    anti = weighted.max(axis=-2, keepdims=True)
    d_good = np.linalg.norm(weighted - ideal, axis=-1)
    d_bad = np.linalg.norm(weighted - anti, axis=-1)
    return ideal.squeeze(axis=-2), anti.squeeze(axis=-2), d_good, d_bad


def rank(matrix, weights, method):
    values = scores(matrix, weights, method)
    return np.argsort(-values, axis=-1, kind="stable")


def winner_name(values, ids):
    return "/".join(x for x, value in zip(ids, values, strict=True)
                    if np.isclose(value, max(values), rtol=0, atol=1e-10))


def weight_ranges(matrix, weights, ids):
    rows = []
    grid = np.linspace(0, 1, 1001)
    for method in ("ahp", "topsis"):
        for index, name in enumerate(CRITERIA):
            adjusted = weights * ((1-grid[:, None]) / (1-weights[index]))
            adjusted[:, index] = grid
            series = scores(matrix, adjusted[:, None, :], method)
            leaders = [winner_name(values, ids) for values in series]
            first = 0
            for end in range(1, len(grid)+1):
                if end == len(grid) or leaders[end] != leaders[first]:
                    rows.append([method, name, grid[first], grid[end-1], leaders[first]])
                    first = end
    return rows


def rank_probabilities(samples, expenses, weights, draws):
    rng = np.random.default_rng(811)
    # Resample a seed block, preserving correlations between both times and
    # between alternatives. Costs deliberately do not enter this bootstrap.
    indexes = rng.integers(len(samples), size=(draws, len(samples)))
    means = samples[indexes].mean(axis=1)
    matrix = np.concatenate((means, np.broadcast_to(expenses, (*means.shape[:-1], 1))), axis=-1)
    result = {}
    for method in ("ahp", "topsis"):
        order = rank(matrix, weights, method)
        result[method] = [np.bincount(order[:, i], minlength=len(expenses)).tolist()
                          for i in range(len(expenses))]
    return {method: (np.array(positions).T / draws).tolist() for method, positions in result.items()}


def mean_ci(values):
    return float(values.mean()), float(t.ppf(.975, len(values)-1) * values.std(ddof=1) / np.sqrt(len(values)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, default=OUT)
    parser.add_argument("--des-runs", type=Path, default=DES_RUNS)
    parser.add_argument("--abm-runs", type=Path, default=ABM_RUNS)
    args = parser.parse_args()
    names, comparisons = read_matrix(ROOT / "weights.csv")
    if names != list(CRITERIA):
        raise ValueError("criterion order in weights.csv does not match the indicators")
    weights, eigenvalue, ci, cr = calculate(comparisons)
    gm = np.exp(np.mean(np.log(comparisons), axis=1))
    gm /= gm.sum()

    data = observations(args.des_runs, args.abm_runs)
    intervals = {key: [mean_ci(np.array(list(data[key].values()))[:, i]) for i in range(3)]
                 for key, *_ in OPTIONS}
    costs = {key: cost for key, _, _, cost, _ in OPTIONS}
    eligible = {key: cost <= BUDGET and intervals[key][2][0] - intervals[key][2][1] >= 98
                for key, cost in costs.items()}
    screening = {}
    for key, _, _, _, _ in OPTIONS:
        for other, *_ in OPTIONS:
            if other == key or not eligible[other]:
                continue
            common = sorted(data[key].keys() & data[other].keys())
            pair = np.array([[data[i][seed][:2] for seed in common] for i in (other, key)]).mean(axis=1)
            a, b = np.r_[pair[0], costs[other]], np.r_[pair[1], costs[key]]
            if np.all(a <= b) and np.any(a < b):
                screening.setdefault(key, []).append(other)
    ids = [key for key, *_ in OPTIONS if key == "A0" or (eligible[key] and key not in screening)]
    common = sorted(set.intersection(*(set(data[key]) for key in ids)))
    samples = np.array([[data[key][seed][:2] for key in ids] for seed in common])
    expenses = np.array([[costs[key]] for key in ids], dtype=float)
    matrix = np.concatenate((samples.mean(axis=0), expenses), axis=1)
    orders = {}
    for method in ("ahp", "topsis", "ahp_minmax", "topsis_minmax"):
        values = scores(matrix, weights, method)
        orders[method] = {
            "scores": values.tolist(),
            "order": [ids[pos] for pos in np.argsort(-values, kind="stable")],
        }

    cost_grid = []
    for sign in (60, 120, 240):
        for digital in (180, 340, 500):
            altered = matrix.copy()
            altered[ids.index("A3"), 2] = sign
            altered[ids.index("A4"), 2] = digital
            cost_grid.append([sign, digital, *[winner_name(scores(altered, weights, m), ids)
                                                for m in ("ahp", "topsis")]])
    p = ids.index("A3")
    q = ids.index("A4")
    draws = 4000
    ideal, anti, good, bad = distances(normalised(matrix, "topsis"), weights)
    report = {
        "criteria": names, "comparisons": comparisons.tolist(), "judgments": JUDGMENTS,
        "lambda_max": eigenvalue, "CI": ci, "RI": RANDOM_INDEX[len(weights)], "CR": cr,
        "eigen_weights": weights.tolist(), "geometric_weights": gm.tolist(),
        "candidates": [[key, rule, n, costs[key], bounds] for key, rule, n, _, bounds in OPTIONS],
        "screening": screening, "coverage_and_cost_pass": eligible, "ids": ids, "intervals": intervals,
        "decision_matrix": matrix.tolist(), "common_seeds": common,
        "pearson": np.corrcoef(matrix.T).tolist(), "orders": orders,
        "ahp_normalised": normalised(matrix, "ahp").tolist(),
        "topsis_normalised": normalised(matrix, "topsis").tolist(),
        "topsis_distances": {"ideal": ideal.tolist(), "anti": anti.tolist(),
                            "to_ideal": good.tolist(), "to_anti": bad.tolist()},
        "weight_ranges": weight_ranges(matrix, weights, ids),
        "rank_probabilities": rank_probabilities(samples, expenses, weights, draws),
        "bootstrap_draws": draws, "cost_grid": cost_grid,
        "paired_B4_minus_C4": [mean_ci(samples[:, p, i]-samples[:, q, i]) for i in range(2)],
    }

    print("Judgments from Lab 3: both groups equal; each preferred to cost by 3.")
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    args.outdir.mkdir(parents=True, exist_ok=True)
    (args.outdir / "decision.json").write_text(json.dumps(
        report, ensure_ascii=False, indent=2, allow_nan=False,
    )+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
