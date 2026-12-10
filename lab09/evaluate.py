"""Run Lab 9 from the fixed synthetic split and save the complete results."""

import argparse
import csv
from fractions import Fraction
import gzip
import hashlib
from itertools import product
import json
from pathlib import Path

import numpy as np

from baseline import predict_baselines
from fis import (
    DOMAINS, FEATURES, INITIAL_RULES, METHODS, REPAIRED_RULES, TERMS, Y,
    activations, aggregate, check_terms, defuzz, fuzzify, infer,
)
from generate_dataset import COLUMNS, PATH, POPULATIONS
from plots import write_figures


OUTPUT = Path(__file__).resolve().parents[1] / "experiments" / "lw9"
THRESHOLDS = range(101)
GRID = {
    "verybroad_start": (.40, .45, .50, .55, .60),
    "small_end": (160, 180, 200, 220, 240),
    "high_start": (32, 46, 60, 74, 88),
}
DEFAULT_POINTS = (.50, 200, 60)


def load_dataset(path):
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise ValueError(f"Expected columns {', '.join(COLUMNS)}")
        rows = list(reader)
    ids = {r["flow_id"] for r in rows}
    if len(ids) != len(rows) or "" in ids:
        raise ValueError("Duplicate or missing flow IDs")
    if any(r["split"] not in {"dev", "test"} or r["behavior"] not in POPULATIONS for r in rows):
        raise ValueError("Invalid split or behavior label")
    if any(int(r["is_scan"]) != POPULATIONS[r["behavior"]][1] for r in rows):
        raise ValueError("Binary label disagrees with behavior label")

    split = {}
    for name in ("dev", "test"):
        group = [r for r in rows if r["split"] == name]
        x = np.array([[float(r[k]) for k in FEATURES] for r in group])
        y = np.array([int(r["is_scan"]) for r in group], dtype=bool)
        behaviors = np.array([r["behavior"] for r in group])
        if not all(np.any(behaviors == behavior) for behavior in POPULATIONS):
            raise ValueError(f"Every behavior must be represented in {name}")
        split[name] = x, y, behaviors
    return split["dev"], split["test"]


def metrics(target, detected):
    detected = np.asarray(detected, dtype=bool)
    tp = int(np.count_nonzero(target & detected))
    fp = int(np.count_nonzero(~target & detected))
    fn = int(np.count_nonzero(target & ~detected))
    tn = len(target) - tp - fp - fn
    return {
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "accuracy": (tp + tn) / len(target),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
    }


def sweep(target, scores):
    return [{"threshold": t, **metrics(target, scores >= t)} for t in THRESHOLDS]


def by_behavior(behaviors, scores, weights, threshold):
    no_rule = weights.max(axis=1) == 0
    table = {}
    for name, (_, label, _) in POPULATIONS.items():
        mask = behaviors == name
        detections = scores[mask] >= threshold
        table[name] = {
            "n": int(mask.sum()), "mean_score": float(scores[mask].mean()),
            "alerts": int(detections.sum()), "alert_rate": float(detections.mean()),
            "errors": int(np.count_nonzero(detections != label)), "no_rule": int(no_rule[mask].sum()),
        }
    return table


def verify_manual():
    """Compute the envelope independently, using exact fractional grid values."""
    parts = (
        (201, 229, lambda y: (y - 20) / 30),
        (230, 670, lambda _: Fraction(1, 10)),
        (671, 729, lambda y: (y - 65) / 20),
        (730, 1000, lambda _: Fraction(2, 5)),
    )
    envelope = [Fraction(0)] * len(Y)
    segments = []
    for lo, hi, height in parts:
        x = [Fraction(i, 10) for i in range(lo, hi + 1)]
        w = [height(value) for value in x]
        envelope[lo:hi + 1] = w
        segments.append((float(sum(w)), float(sum(a * b for a, b in zip(x, w, strict=True)))))

    total = sum(envelope)
    moment = sum(Fraction(i, 10) * w for i, w in enumerate(envelope))
    handbook = [73.705, 79.000, 86.500, 73.000, 100.000]
    sample = [[95, 64, .62]]
    membership = fuzzify(sample)
    weights = activations(membership, INITIAL_RULES)
    np.testing.assert_allclose(weights[0], [2/5, 4/15, 2/5, 1/10, 0, 1/10, 0, 0, 0, 0], atol=1e-12)
    combined = aggregate(weights, INITIAL_RULES)
    np.testing.assert_allclose(combined[0], np.array(envelope, dtype=float), atol=1e-12)
    measured = [float(defuzz(combined, method)[0]) for method in METHODS]
    np.testing.assert_array_equal(np.round(measured, 3), handbook)
    np.testing.assert_allclose(measured[0], float(moment / total), atol=1e-12, rtol=0)

    alternatives = {
        "product_mamdani": float(infer(sample, INITIAL_RULES, tnorm="product")[0][0]),
        "min_larsen": float(infer(sample, INITIAL_RULES, implication="scale")[0][0]),
    }
    np.testing.assert_array_equal(np.round(list(alternatives.values()), 3), [75.933, 78.560])
    scores, zero = infer([[1, 600, .45]], INITIAL_RULES)
    np.testing.assert_array_equal(zero, np.zeros((1, len(INITIAL_RULES))))
    np.testing.assert_array_equal(scores, [0])
    return {
        "features": sample[0],
        "memberships": [{k: float(v[0]) for k, v in col.items()} for col in membership],
        "activations": dict(zip((rule.number for rule in INITIAL_RULES), weights[0].tolist(), strict=True)),
        "segments_weight_and_moment": segments, "weight": float(total), "moment": float(moment),
        "manual_centroid": float(moment / total), "handout": dict(zip(METHODS, handbook, strict=True)),
        "computed": dict(zip(METHODS, measured, strict=True)), "alternative_centroids": alternatives,
        "empty_rule_case": {"features": [1, 600, .45], "score": 0},
    }


def change_terms(points):
    start, end, rate = points
    terms = {feature: mapping.copy() for feature, mapping in TERMS.items()}
    terms["fanout"]["verybroad"] = (start, round(start + .30, 2), 1, 1)
    terms["size"]["small"] = (0, 0, 80, end)
    terms["rate"]["high"] = (rate, 120, 200, 200)
    check_terms(terms)
    return terms


def tune(x_dev, y_dev):
    rows = []
    for points in product(*GRID.values()):
        values, _ = infer(x_dev, terms=change_terms(points))
        best = max(sweep(y_dev, values), key=lambda row: (row["f1"], row["threshold"]))
        rows.append(dict(zip(GRID, points, strict=True)) | best)

    def selection_key(row):
        distance = sum(abs(GRID[k].index(row[k]) - GRID[k].index(base))
                       for k, base in zip(GRID, DEFAULT_POINTS, strict=True))
        return row["f1"], -distance, row["threshold"]

    chosen = max(rows, key=selection_key)
    original = [row for row in rows if tuple(row[key] for key in GRID) == DEFAULT_POINTS][0]
    sensitivity = {}
    for key in GRID:
        isolated = [row for row in rows if all(
            k == key or row[k] == point for k, point in zip(GRID, DEFAULT_POINTS, strict=True)
        )]
        fs = [row["f1"] for row in isolated]
        sensitivity[key] = {"f1_span": max(fs) - min(fs), "rows": isolated}
    return rows, chosen, original, sensitivity


def nearby_opposite_labels(x_dev, y_dev, classes):
    p2p = x_dev[classes == "p2p"]
    scans = x_dev[y_dev]
    spans = np.array([DOMAINS[k][1] - DOMAINS[k][0] for k in FEATURES])
    distances = np.linalg.norm((p2p[:, None, :] - scans[None, :, :]) / spans, axis=2)
    i, j = np.unravel_index(distances.argmin(), distances.shape)
    return {"p2p": p2p[i].tolist(), "scan": scans[j].tolist(),
            "scan_behavior": classes[y_dev][j], "normalized_distance": float(distances[i, j])}


def results(data):
    coverage = check_terms()
    manual = verify_manual()
    (x_dev, y_dev, c_dev), (x_test, y_test, c_test) = load_dataset(data)

    def run_fis(x, y, behaviors, rules, points=DEFAULT_POINTS, threshold=50, **operators):
        scores, weights = infer(x, rules, change_terms(points), **operators)
        return (metrics(y, scores >= threshold), by_behavior(behaviors, scores, weights, threshold),
                scores, weights)

    m0, d0, scores_dev_initial, weights_dev_initial = run_fis(x_dev, y_dev, c_dev, INITIAL_RULES)
    m1, d1, scores_dev_repaired, _ = run_fis(x_dev, y_dev, c_dev, REPAIRED_RULES)
    p2p_flags = (c_dev == "p2p") & (scores_dev_initial >= 50)
    p2p_saved = p2p_flags & (scores_dev_repaired < 50)
    diagnosis = {
        "p2p_false_alarms_initial": int(p2p_flags.sum()),
        "p2p_initial_rule_firings": dict(zip((rule.number for rule in INITIAL_RULES),
                                             (weights_dev_initial[p2p_flags] > 0).sum(axis=0).tolist(), strict=True)),
        "p2p_no_longer_flagged": int(p2p_saved.sum()),
        "slow_empty_initial": d0["slow_scan"]["no_rule"],
        "nearest_opposite_labels": nearby_opposite_labels(x_dev, y_dev, c_dev),
    }
    thresholds = sweep(y_dev, scores_dev_repaired)
    search, chosen, original, sensitivity = tune(x_dev, y_dev)

    # Only after fixing terms and the working threshold do we evaluate test labels.
    test = {}
    test_classes = {}
    for name, rules, points, threshold, operators in (
        ("initial_50", INITIAL_RULES, DEFAULT_POINTS, 50, {}),
        ("repaired_50", REPAIRED_RULES, DEFAULT_POINTS, 50, {}),
        ("repaired_dev_threshold", REPAIRED_RULES, DEFAULT_POINTS, original["threshold"], {}),
        ("tuned", REPAIRED_RULES, tuple(chosen[key] for key in GRID), chosen["threshold"], {}),
        ("product_mamdani_50", REPAIRED_RULES, DEFAULT_POINTS, 50, {"tnorm": "product"}),
        ("min_larsen_50", REPAIRED_RULES, DEFAULT_POINTS, 50, {"implication": "scale"}),
    ):
        test[name], test_classes[name], _, _ = run_fis(x_test, y_test, c_test, rules, points, threshold, **operators)

    test["majority"] = metrics(y_test, np.zeros(len(y_test), dtype=bool))
    predictions, tree = predict_baselines(x_dev, y_dev, x_test)
    test.update({name: metrics(y_test, labels) for name, labels in predictions.items()})
    for name, labels in predictions.items():
        test_classes[name] = {behavior: {"n": int(mask.sum()), "errors": int((labels[mask] != y_test[mask]).sum())}
                              for behavior in POPULATIONS if (mask := c_test == behavior).any()}
    chosen_terms = change_terms(tuple(chosen[key] for key in GRID))
    summary = {
        "dataset": {"path": data.name, "csv_sha256": hashlib.sha256(gzip.decompress(data.read_bytes())).hexdigest(),
                    "dev_rows": len(y_dev), "test_rows": len(y_test),
                    "dev_scans": int(y_dev.sum()), "test_scans": int(y_test.sum())},
        "coverage_at_overlap_midpoints": coverage, "manual": manual,
        "development": {"initial_50": m0, "repaired_50": m1, "initial_by_class": d0,
                        "repaired_by_class": d1, "diagnosis": diagnosis},
        "search": {"candidate_count": len(search), "default_terms": original, "selected": chosen,
                   "sensitivity": sensitivity},
        "test": test, "test_by_class": test_classes, "tree_depth_3": tree,
    }
    return summary, thresholds, search, chosen_terms


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=PATH)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--png-dir", type=Path, help="Also export figures as document-ready PNG files")
    args = parser.parse_args()
    summary, thresholds, search, chosen_terms = results(args.data)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_csv(args.out / "thresholds.csv", thresholds)
    write_csv(args.out / "sensitivity_grid.csv", search)
    write_figures(args.out, args.png_dir, thresholds, summary["search"]["default_terms"], chosen_terms)
    print(f"Mamdani check: {summary['manual']['manual_centroid']:.3f}")
    print("Test observations:", summary["dataset"]["test_rows"])
    for name, row in summary["test"].items():
        print(f"{name:<24} F1={row['f1']:.3f}  precision={row['precision']:.3f}  recall={row['recall']:.3f}")


if __name__ == "__main__":
    main()
