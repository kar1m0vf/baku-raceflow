"""Mamdani inference for three offline flow summaries (handout §9.5–9.8)."""

from collections import namedtuple

import numpy as np


FEATURES = ("rate", "size", "fanout")
DOMAINS = {"rate": (0, 200), "size": (20, 1500), "fanout": (0, 1), "threat": (0, 100)}
Y = np.arange(1001, dtype=float) / 10
METHODS = ("centroid", "bisector", "mom", "som", "lom")

# A central triangle is a trapezoid with b == c. Shoulders include the domain end.
TERMS = {
    "rate": {"low": (0, 0, 5, 20), "medium": (10, 50, 50, 100), "high": (60, 120, 200, 200)},
    "size": {"small": (0, 0, 80, 200), "medium": (150, 500, 500, 900), "large": (700, 1100, 1500, 1500)},
    "fanout": {"narrow": (0, 0, .05, .20), "broad": (.10, .40, .40, .70), "verybroad": (.50, .80, 1, 1)},
    "threat": {"benign": (0, 0, 10, 30), "suspicious": (20, 50, 50, 80), "malicious": (65, 85, 100, 100)},
}

Rule = namedtuple("Rule", "number antecedents consequent reason")
INITIAL_RULES = (
    Rule("R1", ("high", "small", "verybroad"), "malicious", "Быстрое зондирование широкого диапазона"),
    Rule("R2", ("high", "small", "broad"), "malicious", "Быстрые мелкие пробы многих портов"),
    Rule("R3", ("high", None, "verybroad"), "malicious", "Высокая скорость и широкий охват настораживают"),
    Rule("R4", ("medium", "small", "broad"), "suspicious", "Умеренная скорость мелких проб"),
    Rule("R5", (None, "medium", "verybroad"), "suspicious", "Широкий охват требует проверки"),
    Rule("R6", ("medium", "small", "verybroad"), "suspicious", "Мелкие пробы умеренной частоты"),
    Rule("R7", ("high", "large", None), "benign", "Быстрая передача больших объёмов данных"),
    Rule("R8", ("low", None, "narrow"), "benign", "Фоновое соединение с узким охватом"),
    Rule("R9", (None, "large", "narrow"), "benign", "Передача данных ограниченному кругу портов"),
    Rule("R10", ("medium", "medium", "narrow"), "benign", "Обычный интерактивный обмен"),
)
REPAIRED_RULES = INITIAL_RULES + (
    Rule("R11", (None, "large", "verybroad"), "benign", "Распределённая передача крупных пакетов"),
    Rule("R12", ("low", "small", "verybroad"), "malicious", "Редкие мелкие пробы многих портов"),
)


def trap(x, a, b, c, d):
    x = np.asarray(x)
    left = (x - a) / (b - a) if a < b else x >= a
    right = (d - x) / (d - c) if c < d else x <= d
    return np.clip(np.minimum(left, right), 0.0, 1.0)


def check_terms(terms=TERMS):
    """Check endpoints and piecewise-linear intervals, plus adjacent overlap."""
    coverage = {}
    for variable, (lo, hi) in DOMAINS.items():
        curves = tuple(terms[variable].values())
        if any(not a <= b <= c <= d or a == d for a, b, c, d in curves):
            raise ValueError(f"Unordered membership points for {variable}")
        points = sorted({lo, hi, *(p for curve in curves for p in curve if lo < p < hi)})
        crossings = []
        for left, right in zip(curves, curves[1:]):
            midpoint = (max(lo, left[0], right[0]) + min(hi, left[3], right[3])) / 2
            overlap = float(min(trap(midpoint, *left), trap(midpoint, *right)))
            if overlap <= 0:
                raise ValueError(f"Adjacent terms do not overlap for {variable}")
            crossings.append(overlap)
        samples = points + [(a + b) / 2 for a, b in zip(points, points[1:])]
        if np.max([trap(samples, *curve) for curve in curves], axis=0).min() <= 0:
            raise ValueError(f"Uncovered points in the domain for {variable}")
        coverage[variable] = crossings
    return coverage


def fuzzify(flows, terms=TERMS):
    flows = np.asarray(flows, dtype=float)
    bounds = np.array([DOMAINS[feature] for feature in FEATURES])
    if flows.ndim != 2 or flows.shape[1] != len(FEATURES):
        raise ValueError("Expected columns rate, size, fanout")
    if not np.isfinite(flows).all() or np.any(flows < bounds[:, 0]) or np.any(flows > bounds[:, 1]):
        raise ValueError("Flow summaries outside the declared domains")
    return [
        {name: trap(column, *points) for name, points in terms[feature].items()}
        for feature, column in zip(FEATURES, flows.T, strict=True)
    ]


def activations(memberships, rules, tnorm="min"):
    reduce = {"min": np.minimum.reduce, "product": np.multiply.reduce}[tnorm]
    return np.column_stack([
        reduce([column[name] for column, name in zip(memberships, rule.antecedents, strict=True) if name])
        for rule in rules
    ])


def aggregate(weights, rules, terms=TERMS, implication="min"):
    imply = {"min": np.minimum, "scale": np.multiply}[implication]
    combined = np.zeros((len(weights), Y.size))
    for name, points in terms["threat"].items():
        # With max aggregation, the strongest activation subsumes weaker ones
        # sharing this consequent for either clipping or multiplication.
        columns = [i for i, rule in enumerate(rules) if rule.consequent == name]
        if columns:
            heights = weights[:, columns].max(axis=1, keepdims=True)
            np.maximum(combined, imply(heights, trap(Y, *points)), out=combined)
    return combined


def defuzz(combined, method="centroid"):
    total = combined.sum(axis=1)
    fired = total > 0
    if method == "centroid":
        return np.divide((combined * Y).sum(axis=1), total, out=np.zeros(len(total)), where=fired)
    if method == "bisector":
        scores = Y[np.argmax(combined.cumsum(axis=1) >= total[:, None] / 2, axis=1)]
    elif method in ("mom", "som", "lom"):
        maxima = np.isclose(combined, combined.max(axis=1, keepdims=True), rtol=0, atol=1e-12)
        first = Y[np.argmax(maxima, axis=1)]
        last = Y[len(Y) - 1 - np.argmax(maxima[:, ::-1], axis=1)]
        scores = {"mom": lambda: (maxima * Y).sum(axis=1) / maxima.sum(axis=1),
                  "som": lambda: first, "lom": lambda: last}[method]()
    else:
        raise ValueError(f"Unknown defuzzification method: {method}")
    return np.where(fired, scores, 0.0)


def infer(flows, rules=REPAIRED_RULES, terms=TERMS, *, tnorm="min", implication="min", method="centroid"):
    weights = activations(fuzzify(flows, terms), rules, tnorm)
    scores = np.empty(len(weights))
    for start in range(0, len(weights), 256):
        batch = slice(start, start + 256)
        scores[batch] = defuzz(aggregate(weights[batch], rules, terms, implication), method)
    # Preserve exact threshold ties such as the centroid of a symmetric term at 50.
    return scores.round(12), weights
