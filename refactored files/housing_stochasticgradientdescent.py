"""A clear stochastic gradient descent implementation for linear regression.

Unlike batch gradient descent, this model updates its parameters after every
individual training example. Inputs are standardized from the training set,
and the examples are shuffled before each epoch.

Run: python "2_Stochastic_Gradient_Descent_(SGD).py"
Dependencies: numpy and matplotlib
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np


class StochasticGradientDescentRegressor:
    """Linear regression trained with one-example-at-a-time SGD.

    Parameters
    ----------
    learning_rate : float
        Positive step size for each example update.
    n_epochs : int
        Maximum number of passes over the training data.
    tolerance : float
        Stop when epoch loss improvement stays below this threshold for
        ``patience`` consecutive epochs.
    patience : int
        Consecutive low-improvement epochs needed for early stopping.
    random_state : int or None
        Seed controlling the per-epoch shuffle.
    standardize : bool
        Standardize each feature using training data statistics.
    """

    def __init__(
        self,
        learning_rate: float = 0.01,
        n_epochs: int = 300,
        tolerance: float = 1e-8,
        patience: int = 15,
        random_state: int | None = 42,
        standardize: bool = True,
    ) -> None:
        if learning_rate <= 0:
            raise ValueError("learning_rate must be greater than 0")
        if n_epochs < 1:
            raise ValueError("n_epochs must be at least 1")
        if tolerance < 0:
            raise ValueError("tolerance cannot be negative")
        if patience < 1:
            raise ValueError("patience must be at least 1")

        self.learning_rate = learning_rate
        self.n_epochs = n_epochs
        self.tolerance = tolerance
        self.patience = patience
        self.random_state = random_state
        self.standardize = standardize
        self.weights_: np.ndarray | None = None
        self.bias_: float | None = None
        self.feature_mean_: np.ndarray | None = None
        self.feature_scale_: np.ndarray | None = None
        self.loss_history_: list[float] = []
        self.n_epochs_run_: int = 0

    @staticmethod
    def _as_2d_features(X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("X must be a non-empty 1D or 2D numeric array")
        if not np.isfinite(X).all():
            raise ValueError("X must contain only finite values")
        return X

    def fit(self, X: np.ndarray, y: np.ndarray) -> "StochasticGradientDescentRegressor":
        """Train the model and store mean squared error after every epoch."""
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

        rng = np.random.default_rng(self.random_state)
        weights = np.zeros(X.shape[1], dtype=float)
        bias = float(y.mean())
        self.loss_history_ = []
        best_loss = np.inf
        stale_epochs = 0

        for epoch in range(self.n_epochs):
            for index in rng.permutation(len(X_work)):
                # Update after each individual example. For squared error
                # (prediction - target)^2, gradients are 2*error*x and 2*error.
                error = float(X_work[index] @ weights + bias - y[index])
                weights -= self.learning_rate * (2.0 * error * X_work[index])
                bias -= self.learning_rate * (2.0 * error)

            epoch_predictions = X_work @ weights + bias
            epoch_loss = float(np.mean((epoch_predictions - y) ** 2))
            self.loss_history_.append(epoch_loss)
            self.n_epochs_run_ = epoch + 1

            if best_loss - epoch_loss > self.tolerance:
                best_loss = epoch_loss
                stale_epochs = 0
            else:
                stale_epochs += 1
                if stale_epochs >= self.patience:
                    break

        # Convert learned standardized-space coefficients to input units.
        self.weights_ = weights / self.feature_scale_
        self.bias_ = float(bias - self.feature_mean_ @ self.weights_)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict target values for one or more rows."""
        if self.weights_ is None or self.bias_ is None:
            raise RuntimeError("Call fit() before predict().")
        X = self._as_2d_features(X)
        if X.shape[1] != len(self.weights_):
            raise ValueError(f"Expected {len(self.weights_)} features, got {X.shape[1]}")
        return X @ self.weights_ + self.bias_

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Return coefficient of determination (R-squared)."""
        y = np.asarray(y, dtype=float).reshape(-1)
        predictions = self.predict(X)
        if len(y) != len(predictions):
            raise ValueError("X and y must contain the same number of samples")
        total = float(np.sum((y - y.mean()) ** 2))
        if total == 0:
            return 1.0 if np.allclose(y, predictions) else 0.0
        return 1.0 - float(np.sum((y - predictions) ** 2)) / total


def main() -> None:
    # Reproducible house-size example: price = 4.2*size + 7.5 + noise.
    rng = np.random.default_rng(42)
    X = rng.uniform(0, 10, size=120)
    y = 4.2 * X + 7.5 + rng.normal(0, 3.0, size=len(X))

    # Hold out the last 20% for evaluation; only training data updates weights.
    split_index = int(0.8 * len(X))
    X_train, X_test = X[:split_index], X[split_index:]
    y_train, y_test = y[:split_index], y[split_index:]

    model = StochasticGradientDescentRegressor(
        learning_rate=0.01,
        n_epochs=300,
        tolerance=1e-8,
        patience=20,
        random_state=42,
    ).fit(X_train, y_train)

    predictions = model.predict(X_test)
    test_mse = float(np.mean((y_test - predictions) ** 2))
    print("Stochastic gradient descent linear regression")
    print(f"Epochs: {model.n_epochs_run_}")
    print(f"Learned slope: {model.weights_[0]:.3f} (true value: 4.2)")
    print(f"Learned intercept: {model.bias_:.3f} (true value: 7.5)")
    print(f"Test MSE: {test_mse:.3f}")
    print(f"Test R-squared: {model.score(X_test, y_test):.3f}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(range(1, model.n_epochs_run_ + 1), model.loss_history_)
    axes[0].set(title="Training loss by epoch", xlabel="Epoch", ylabel="Mean squared error")
    axes[0].grid(True, alpha=0.3)

    axes[1].scatter(X_train, y_train, label="Training data", alpha=0.65)
    axes[1].scatter(X_test, y_test, label="Test data", alpha=0.8)
    line = np.linspace(float(X.min()), float(X.max()), 200)
    axes[1].plot(line, model.predict(line), color="black", label="SGD fit")
    axes[1].set(title="Linear regression fit", xlabel="House size (scaled units)", ylabel="Price (scaled units)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
