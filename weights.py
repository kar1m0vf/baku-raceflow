"""Compute Saaty weights and the consistency ratio of a reciprocal matrix."""

import argparse
import csv
from fractions import Fraction
from pathlib import Path

import numpy as np


RANDOM_INDEX = {1: 0.0, 2: 0.0, 3: 0.58, 4: 0.90, 5: 1.12,
                6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49}


def read_matrix(path: Path) -> tuple[list[str], np.ndarray]:
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = [row for row in csv.reader(source) if row and not row[0].startswith("#")]
    if not rows or rows[0][0] != "criterion":
        raise ValueError("The first column must be named criterion")
    names = rows[0][1:]
    if not 1 <= len(names) <= 10 or len(set(names)) != len(names) or not all(names):
        raise ValueError("Supply 1 to 10 distinct, nonempty criteria")
    if [row[0] for row in rows[1:]] != names or any(len(row) != len(names) + 1 for row in rows):
        raise ValueError("Row names and matrix shape must match the column names")
    matrix = np.array([[float(Fraction(value)) for value in row[1:]] for row in rows[1:]])
    if not (np.isfinite(matrix).all() and np.all(matrix > 0)):
        raise ValueError("All comparisons must be positive and finite")
    if not np.allclose(np.diag(matrix), 1) or not np.allclose(matrix * matrix.T, 1):
        raise ValueError("The comparison matrix must be reciprocal with a unit diagonal")
    return names, matrix


def calculate(matrix: np.ndarray) -> tuple[np.ndarray, float, float, float]:
    eigenvalues, vectors = np.linalg.eig(matrix)
    principal = int(np.argmax(eigenvalues.real))
    eigenvalue = float(eigenvalues[principal].real)
    vector = vectors[:, principal].real
    weights = vector / vector.sum()
    size = len(matrix)
    index = max(0.0, (eigenvalue - size) / (size - 1)) if size > 1 else 0.0
    random_index = RANDOM_INDEX[size]
    ratio = index / random_index if random_index else 0.0
    return weights, eigenvalue, index, ratio


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix", type=Path)
    args = parser.parse_args()
    try:
        names, matrix = read_matrix(args.matrix)
        values, eigenvalue, index, ratio = calculate(matrix)
    except (OSError, ValueError, ZeroDivisionError, OverflowError, np.linalg.LinAlgError) as error:
        parser.exit(1, f"ERROR: {error}\n")

    print("Reciprocal matrix: OK")
    for name, value in zip(names, values, strict=True):
        print(f"  {name:<20} {value:.4f}")
    print(f"lambda_max  {eigenvalue:.4f}")
    print(f"CI          {index:.4f}")
    print(f"CR          {ratio:.4f}  {'ACCEPTABLE' if ratio <= 0.10 else 'REVISE'}")


if __name__ == "__main__":
    main()
