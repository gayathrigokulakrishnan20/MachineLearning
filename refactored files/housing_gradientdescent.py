"""A clear batch gradient descent implementation for linear regression.

This example fits y = X @ weights + bias by minimizing mean squared error.
The class standardizes features using training-set statistics, which makes the
learning rate easier to choose. Only NumPy and Matplotlib are required.

Run: python 1_Gradient_Descent.py
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np


class GradientDescentRegressor:
    """Linear regression trained with full-batch gradient descent.

    Parameters
    ----------
    learning_rate : float
        Positive step size for each gradient update.
    n_iterations : int
        Maximum number of full passes over the training data.
    tolerance : float
        Stop when the absolute loss change is at most this value for
        ``patience`` consecutive iterations.
    patience : int
        Number of consecutive small loss changes required for early stopping.
    standardize : bool
        Standardize features using the training set's mean and standard
        deviation. The learned intercept and weights remain in original units.
    """

    def __init__(
        self,
        learning_rate: float = 0.05,
        n_iterations: int = 2_000,
        tolerance: float = 1e-10,
        patience: int = 5,
        standardize: bool = True,
    ) -> None:
        if learning_rate <= 0:
            raise ValueError("learning_rate must be greater than 0")
        if n_iterations < 1:
            raise ValueError("n_iterations must be at least 1")
        if tolerance < 0:
            raise ValueError("tolerance cannot be negative")
        if patience < 1:
            raise ValueError("patience must be at least 1")

        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.tolerance = tolerance
        self.patience = patience
        self.standardize = standardize
        self.weights_: np.ndarray | None = None
        self.bias_: float | None = None
        self.loss_history_: list[float] = []
        self.n_iter_: int = 0
        self.feature_mean_: np.ndarray | None = None
        self.feature_scale_: np.ndarray | None = None

    @staticmethod
    def _as_2d_features(X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        if X.ndim != 2:
            raise ValueError("X must be a 1D or 2D numeric array")
        if X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("X must contain at least one row and one feature")
        if not np.isfinite(X).all():
            raise ValueError("X must contain only finite values")
        return X

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GradientDescentRegressor":
        """Fit the model and retain the MSE at each iteration."""
        X = self._as_2d_features(X)
        y = np.asarray(y, dtype=float).reshape(-1)
        if len(y) != len(X):
            raise ValueError("X and y must contain the same number of samples")
        if not np.isfinite(y).all():
            raise ValueError("y must contain only finite values")

        if self.standardize:
            self.feature_mean_ = X.mean(axis=0)
            self.feature_scale_ = X.std(axis=0)
            self.feature_scale_[self.feature_scale_ == 0] = 1.0
            X_work = (X - self.feature_mean_) / self.feature_scale_
        else:
            self.feature_mean_ = np.zeros(X.shape[1])
            self.feature_scale_ = np.ones(X.shape[1])
            X_work = X

        n_samples, n_features = X_work.shape
        weights = np.zeros(n_features, dtype=float)
        bias = float(y.mean())
        previous_loss = np.inf
        small_change_count = 0
        self.loss_history_ = []

        for iteration in range(self.n_iterations):
            predictions = X_work @ weights + bias
            errors = predictions - y
            loss = float(np.mean(errors**2))
            self.loss_history_.append(loss)

            # For MSE = (1/n) * sum((prediction - y)^2):
            # dMSE/dw = (2/n) X.T @ errors; dMSE/db = (2/n) sum(errors).
            gradient_weights = (2.0 / n_samples) * (X_work.T @ errors)
            gradient_bias = 2.0 * float(errors.mean())
            weights -= self.learning_rate * gradient_weights
            bias -= self.learning_rate * gradient_bias
            self.n_iter_ = iteration + 1

            if abs(previous_loss - loss) <= self.tolerance:
                small_change_count += 1
                if small_change_count >= self.patience:
                    break
            else:
                small_change_count = 0
            previous_loss = loss

        # Convert standardized-space coefficients back to the original feature units.
        self.weights_ = weights / self.feature_scale_
        self.bias_ = float(bias - self.feature_mean_ @ self.weights_)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict target values for one or more samples."""
        if self.weights_ is None or self.bias_ is None:
            raise RuntimeError("Call fit() before predict().")
        X = self._as_2d_features(X)
        if X.shape[1] != len(self.weights_):
            raise ValueError(f"Expected {len(self.weights_)} features, got {X.shape[1]}")
        return X @ self.weights_ + self.bias_

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Return the coefficient of determination (R-squared)."""
        y = np.asarray(y, dtype=float).reshape(-1)
        predictions = self.predict(X)
        if len(y) != len(predictions):
            raise ValueError("X and y must contain the same number of samples")
        total_sum_squares = float(np.sum((y - y.mean()) ** 2))
        if total_sum_squares == 0:
            return 1.0 if np.allclose(y, predictions) else 0.0
        residual_sum_squares = float(np.sum((y - predictions) ** 2))
        return 1.0 - residual_sum_squares / total_sum_squares


def main() -> None:
    # Reproducible one-feature example: y = 4.2x + 7.5 + noise.
    rng = np.random.default_rng(42)
    X = rng.uniform(0, 10, size=120)
    y = 4.2 * X + 7.5 + rng.normal(0, 3.0, size=len(X))

    # A deterministic holdout split keeps the test set out of training.
    split_index = int(0.8 * len(X))
    X_train, X_test = X[:split_index], X[split_index:]
    y_train, y_test = y[:split_index], y[split_index:]

    model = GradientDescentRegressor(
        learning_rate=0.05,
        n_iterations=2_000,
        tolerance=1e-10,
        patience=10,
    ).fit(X_train, y_train)

    test_predictions = model.predict(X_test)
    test_mse = float(np.mean((y_test - test_predictions) ** 2))
    print("Batch gradient descent linear regression")
    print(f"Iterations: {model.n_iter_}")
    print(f"Learned slope: {model.weights_[0]:.3f} (true value: 4.2)")
    print(f"Learned intercept: {model.bias_:.3f} (true value: 7.5)")
    print(f"Test MSE: {test_mse:.3f}")
    print(f"Test R-squared: {model.score(X_test, y_test):.3f}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(range(1, model.n_iter_ + 1), model.loss_history_)
    axes[0].set(title="Training loss", xlabel="Iteration", ylabel="Mean squared error")
    axes[0].grid(True, alpha=0.3)

    axes[1].scatter(X_train, y_train, label="Training data", alpha=0.65)
    axes[1].scatter(X_test, y_test, label="Test data", alpha=0.8)
    x_line = np.linspace(float(X.min()), float(X.max()), 200)
    axes[1].plot(x_line, model.predict(x_line), color="black", label="Gradient descent fit")
    axes[1].set(title="Linear regression fit", xlabel="X", ylabel="y")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
