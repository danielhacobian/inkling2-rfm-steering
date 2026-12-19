"""Fit the existing adaptive-bandwidth RFM on response-language activations."""

from pathlib import Path

import numpy as np

from scripts.rfm import calc_sig, recur_rfm


DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def fit_direction(X, y, *, reg=0.1, rounds=2):
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    if (
        X.ndim != 2
        or X.shape[1] == 0
        or y.shape != (len(X),)
        or set(y) != {0, 1}
    ):
        raise ValueError("Expected activation rows with both binary language labels.")
    if not np.isfinite(X).all():
        raise ValueError("Activations must be finite.")
    if not isinstance(rounds, (int, np.integer)) or rounds < 1:
        raise ValueError("Use at least one whole RFM round.")
    if not np.isfinite(reg) or reg <= 0:
        raise ValueError("Use a finite, positive regularizer.")

    # Every training difference and its RFM gradient stays in this subspace.
    # Fitting there preserves the learned geometry while shrinking the metric.
    centered = X - X.mean(axis=0)
    _, singular_values, axes = np.linalg.svd(centered, full_matrices=False)
    tolerance = singular_values[0] * max(centered.shape) * np.finfo(X.dtype).eps
    rank = int(np.count_nonzero(singular_values > tolerance))
    if rank == 0:
        raise ValueError("All training activations coincide.")
    basis = axes[:rank]
    coordinates = centered @ basis.T
    print(f"Training subspace: {X.shape[1]} features -> {rank} dimensions", flush=True)

    metric = np.eye(rank)
    sigma = calc_sig(coordinates, metric)
    metric = recur_rfm(coordinates, metric, y, sigma, reg, rounds)
    eigenvalues, eigenvectors = np.linalg.eigh(metric)
    if not np.isfinite(eigenvalues).all() or eigenvalues[-1] <= 0:
        raise ValueError("RFM did not learn a positive feature direction.")

    direction = basis.T @ eigenvectors[:, -1]
    direction /= np.linalg.norm(direction)
    scores = X @ direction
    if scores[y == 1].mean() < scores[y == 0].mean():
        direction = -direction
    return direction.astype(np.float32)


def main():
    with np.load(DATA_DIR / "layer20_response_language_train.npz") as data:
        X, y = data["X_train"], data["y_train"]

    direction = fit_direction(X, y)
    scores = X @ direction
    output = DATA_DIR / "layer20_response_language_direction.npy"
    np.save(output, direction)
    print(f"Spanish mean: {scores[y == 1].mean():+.4f}")
    print(f"English mean: {scores[y == 0].mean():+.4f}")
    print(f"Saved {output.name}: {direction.shape}, norm {np.linalg.norm(direction):.6f}")


if __name__ == "__main__":
    main()
