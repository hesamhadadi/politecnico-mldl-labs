from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from utils.visualization import plot_regression_fit


@dataclass
class LinearRegressionResult:
    weight: float
    bias: float
    mse: float
    plot_path: str


def make_regression_data(n_samples: int = 120, noise_std: float = 0.3, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.uniform(-2.0, 2.0, size=(n_samples, 1))
    y = 2.5 * x + 1.2 + rng.normal(0.0, noise_std, size=(n_samples, 1))
    return x, y


def fit_linear_regression_closed_form(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    x_aug = np.hstack([x, np.ones((x.shape[0], 1))])
    theta = np.linalg.pinv(x_aug.T @ x_aug) @ x_aug.T @ y
    return float(theta[0, 0]), float(theta[1, 0])


def run_lab1(output_dir: str | Path = "outputs") -> LinearRegressionResult:
    x, y = make_regression_data()
    w, b = fit_linear_regression_closed_form(x, y)
    y_pred = w * x + b
    mse = float(np.mean((y_pred - y) ** 2))
    output_path = Path(output_dir) / "lab1_linear_regression.png"
    plot_path = plot_regression_fit(x, y, y_pred, output_path, title=f"Lab1 Linear Regression (MSE={mse:.4f})")
    return LinearRegressionResult(weight=w, bias=b, mse=mse, plot_path=plot_path)


if __name__ == "__main__":
    result = run_lab1()
    print(f"Lab1 done | w={result.weight:.4f}, b={result.bias:.4f}, mse={result.mse:.4f}")
    print(f"Plot saved to: {result.plot_path}")
