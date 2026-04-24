from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _prepare_output_path(output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def plot_regression_fit(
    x: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_path: str | Path,
    title: str = "Linear Regression Fit",
) -> str:
    path = _prepare_output_path(output_path)
    order = np.argsort(x.reshape(-1))

    plt.figure(figsize=(8, 5))
    plt.scatter(x, y_true, alpha=0.7, label="Samples")
    plt.plot(x.reshape(-1)[order], y_pred.reshape(-1)[order], color="crimson", linewidth=2, label="Prediction")
    plt.title(title)
    plt.xlabel("x")
    plt.ylabel("y")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return str(path)


def plot_binary_decision_boundary(
    x: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    bias: float,
    output_path: str | Path,
    title: str = "Binary Classification Decision Boundary",
) -> str:
    path = _prepare_output_path(output_path)

    x_min, x_max = x[:, 0].min() - 0.5, x[:, 0].max() + 0.5
    y_min, y_max = x[:, 1].min() - 0.5, x[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200), np.linspace(y_min, y_max, 200))
    grid = np.c_[xx.ravel(), yy.ravel()]
    probs = 1.0 / (1.0 + np.exp(-(grid @ weights + bias)))
    zz = probs.reshape(xx.shape)

    plt.figure(figsize=(8, 6))
    plt.contourf(xx, yy, zz, levels=np.linspace(0, 1, 11), alpha=0.4, cmap="RdBu")
    plt.contour(xx, yy, zz, levels=[0.5], colors="black", linewidths=2)
    plt.scatter(x[y == 0, 0], x[y == 0, 1], label="Class 0", alpha=0.8)
    plt.scatter(x[y == 1, 0], x[y == 1, 1], label="Class 1", alpha=0.8)
    plt.title(title)
    plt.xlabel("feature_1")
    plt.ylabel("feature_2")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return str(path)
