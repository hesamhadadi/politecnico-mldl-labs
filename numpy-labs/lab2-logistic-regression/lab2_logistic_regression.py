from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from utils.visualization import plot_binary_decision_boundary


@dataclass
class LogisticRegressionResult:
    weights: np.ndarray
    bias: float
    accuracy: float
    plot_path: str


def make_classification_data(n_samples: int = 200, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    half = n_samples // 2
    class0 = rng.normal(loc=[-1.2, -1.0], scale=0.6, size=(half, 2))
    class1 = rng.normal(loc=[1.1, 1.0], scale=0.7, size=(n_samples - half, 2))
    x = np.vstack([class0, class1])
    y = np.concatenate([np.zeros(half, dtype=int), np.ones(n_samples - half, dtype=int)])
    return x, y


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -50, 50)
    return 1.0 / (1.0 + np.exp(-z))


def train_logistic_regression(
    x: np.ndarray,
    y: np.ndarray,
    lr: float = 0.1,
    epochs: int = 1000,
) -> tuple[np.ndarray, float]:
    n_samples, n_features = x.shape
    w = np.zeros(n_features, dtype=float)
    b = 0.0

    y_float = y.astype(float)
    for _ in range(epochs):
        preds = _sigmoid(x @ w + b)
        err = preds - y_float
        dw = (x.T @ err) / n_samples
        db = float(np.mean(err))
        w -= lr * dw
        b -= lr * db
    return w, b


def run_lab2(output_dir: str | Path = "outputs") -> LogisticRegressionResult:
    x, y = make_classification_data()
    w, b = train_logistic_regression(x, y)
    probs = _sigmoid(x @ w + b)
    preds = (probs >= 0.5).astype(int)
    accuracy = float(np.mean(preds == y))
    output_path = Path(output_dir) / "lab2_logistic_boundary.png"
    plot_path = plot_binary_decision_boundary(x, y, w, b, output_path, title=f"Lab2 Logistic Regression (Acc={accuracy:.3f})")
    return LogisticRegressionResult(weights=w, bias=b, accuracy=accuracy, plot_path=plot_path)


if __name__ == "__main__":
    result = run_lab2()
    print(f"Lab2 done | accuracy={result.accuracy:.4f}, bias={result.bias:.4f}, weights={result.weights}")
    print(f"Plot saved to: {result.plot_path}")
