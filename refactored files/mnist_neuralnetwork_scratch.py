"""Build a binary neural network from scratch with NumPy using XOR.

Run from this directory::

    python "Build a NN from scratch (using numpy)  with steps and explanation.py"

The network has two input nodes, two sigmoid hidden nodes, and one sigmoid
output node. It implements initialization, forward propagation, binary
cross-entropy, backpropagation, gradient descent, and prediction without a
neural-network framework. Scikit-learn is not required.
"""

from __future__ import annotations

import argparse
from typing import Optional, Sequence

import numpy as np


class NumpyNeuralNetwork:
    """A small fully connected network trained with batch gradient descent."""

    def __init__(
        self,
        input_size: int = 2,
        hidden_size: int = 2,
        output_size: int = 1,
        learning_rate: float = 1.0,
        seed: int = 0,
    ) -> None:
        if min(input_size, hidden_size, output_size) < 1:
            raise ValueError("layer sizes must be positive")
        if output_size != 1:
            raise ValueError("this binary-classification example requires one output node")
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.learning_rate = learning_rate
        self.seed = seed
        self._initialize_parameters()

    def _initialize_parameters(self) -> None:
        """Step 1: initialize weights and biases with reproducible Xavier scales."""
        rng = np.random.default_rng(self.seed)
        limit1 = np.sqrt(6.0 / (self.input_size + self.hidden_size))
        limit2 = np.sqrt(6.0 / (self.hidden_size + self.output_size))
        self.W1 = rng.uniform(-limit1, limit1, (self.input_size, self.hidden_size))
        self.b1 = np.zeros((1, self.hidden_size), dtype=np.float64)
        self.W2 = rng.uniform(-limit2, limit2, (self.hidden_size, self.output_size))
        self.b2 = np.zeros((1, self.output_size), dtype=np.float64)

    @staticmethod
    def sigmoid(values: np.ndarray) -> np.ndarray:
        """Step 2: sigmoid activation, clipped to avoid exponential overflow."""
        values = np.clip(values, -500.0, 500.0)
        return 1.0 / (1.0 + np.exp(-values))

    @staticmethod
    def binary_cross_entropy(y_true: np.ndarray, y_probability: np.ndarray) -> float:
        """Step 4: average binary cross-entropy across examples and outputs."""
        epsilon = 1e-12
        probability = np.clip(y_probability, epsilon, 1.0 - epsilon)
        return float(-np.mean(y_true * np.log(probability) + (1.0 - y_true) * np.log(1.0 - probability)))

    def _validate_data(self, features: np.ndarray, labels: Optional[np.ndarray] = None):
        x = np.asarray(features, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self.input_size or x.shape[0] == 0:
            raise ValueError(f"features must have shape (n, {self.input_size})")
        if not np.isfinite(x).all():
            raise ValueError("features must contain only finite values")
        if labels is None:
            return x
        y = np.asarray(labels, dtype=np.float64)
        if y.ndim == 1:
            y = y.reshape(-1, 1)
        if y.shape != (x.shape[0], self.output_size):
            raise ValueError(f"labels must have shape ({x.shape[0]}, {self.output_size})")
        if not np.isfinite(y).all() or not np.isin(y, [0.0, 1.0]).all():
            raise ValueError("labels must contain only finite binary values 0 and 1")
        return x, y

    def forward(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Step 3: calculate hidden and output activations (forward pass)."""
        x = self._validate_data(features)
        z1 = x @ self.W1 + self.b1
        hidden = self.sigmoid(z1)
        z2 = hidden @ self.W2 + self.b2
        probability = self.sigmoid(z2)
        return hidden, probability

    def backward(self, features: np.ndarray, labels: np.ndarray, hidden: np.ndarray, probability: np.ndarray):
        """Step 5: use the chain rule to calculate gradients for each parameter."""
        x, y = self._validate_data(features, labels)
        sample_count = x.shape[0]
        # For sigmoid output plus BCE, these derivatives simplify to A2 - y.
        dz2 = (probability - y) / sample_count
        dW2 = hidden.T @ dz2
        db2 = np.sum(dz2, axis=0, keepdims=True)
        da1 = dz2 @ self.W2.T
        dz1 = da1 * hidden * (1.0 - hidden)
        dW1 = x.T @ dz1
        db1 = np.sum(dz1, axis=0, keepdims=True)
        return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}

    def update(self, gradients: dict[str, np.ndarray]) -> None:
        """Step 6: gradient-descent update: parameter -= learning_rate * gradient."""
        for name in ("W1", "b1", "W2", "b2"):
            setattr(self, name, getattr(self, name) - self.learning_rate * gradients[name])

    def fit(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        epochs: int = 10_000,
        report_every: int = 1_000,
        verbose: bool = False,
    ) -> "NumpyNeuralNetwork":
        """Step 7: train with full-batch gradient descent and record every loss."""
        x, y = self._validate_data(features, labels)
        if epochs < 1:
            raise ValueError("epochs must be positive")
        if report_every < 1:
            raise ValueError("report_every must be positive")
        self.loss_history: list[float] = []
        for epoch in range(epochs):
            hidden, probability = self.forward(x)
            loss = self.binary_cross_entropy(y, probability)
            self.loss_history.append(loss)
            gradients = self.backward(x, y, hidden, probability)
            self.update(gradients)
            if verbose and (epoch % report_every == 0 or epoch == epochs - 1):
                print(f"Epoch {epoch + 1:>5}/{epochs}: BCE loss = {loss:.6f}")
        return self

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        """Return probability estimates for class 1."""
        return self.forward(features)[1]

    def predict(self, features: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Map output probabilities to binary labels using the chosen threshold."""
        if not 0 < threshold < 1:
            raise ValueError("threshold must be between 0 and 1")
        return (self.predict_proba(features) >= threshold).astype(np.int64)

    def gradient_check(self, features: np.ndarray, labels: np.ndarray, epsilon: float = 1e-5) -> float:
        """Compare one analytic gradient with a finite-difference estimate."""
        x, y = self._validate_data(features, labels)
        hidden, probability = self.forward(x)
        analytic = self.backward(x, y, hidden, probability)["W1"][0, 0]
        original = self.W1[0, 0]
        self.W1[0, 0] = original + epsilon
        loss_plus = self.binary_cross_entropy(y, self.forward(x)[1])
        self.W1[0, 0] = original - epsilon
        loss_minus = self.binary_cross_entropy(y, self.forward(x)[1])
        self.W1[0, 0] = original
        numeric = (loss_plus - loss_minus) / (2.0 * epsilon)
        return float(abs(analytic - numeric) / max(1e-8, abs(analytic) + abs(numeric)))

    @staticmethod
    def classification_metrics(labels: np.ndarray, predictions: np.ndarray) -> dict[str, object]:
        """Calculate accuracy, precision, recall, F1, and a 2x2 confusion matrix."""
        y_true = np.asarray(labels, dtype=np.int64).reshape(-1)
        y_pred = np.asarray(predictions, dtype=np.int64).reshape(-1)
        if y_true.shape != y_pred.shape or y_true.size == 0:
            raise ValueError("labels and predictions must be non-empty arrays of equal length")
        tp = int(np.sum((y_true == 1) & (y_pred == 1)))
        tn = int(np.sum((y_true == 0) & (y_pred == 0)))
        fp = int(np.sum((y_true == 0) & (y_pred == 1)))
        fn = int(np.sum((y_true == 1) & (y_pred == 0)))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return {
            "accuracy": (tp + tn) / y_true.size,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "confusion_matrix": np.array([[tn, fp], [fn, tp]], dtype=int),
        }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=10_000, help="full-batch gradient descent steps")
    parser.add_argument("--learning-rate", type=float, default=1.0)
    args = parser.parse_args(argv)

    # XOR truth table. Two hidden sigmoid neurons are sufficient to learn it.
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float64)
    y = np.array([[0], [1], [1], [0]], dtype=np.int64)
    network = NumpyNeuralNetwork(learning_rate=args.learning_rate, seed=0)

    print("Steps: initialize -> forward pass -> BCE loss -> backpropagate -> update weights")
    gradient_error = network.gradient_check(X, y)
    print(f"Gradient check relative error: {gradient_error:.2e}")
    network.fit(X, y, epochs=args.epochs, verbose=True)

    probabilities = network.predict_proba(X)
    predictions = network.predict(X)
    metrics = network.classification_metrics(y, predictions)
    print("\nXOR results:")
    for row, target, probability, prediction in zip(X.astype(int), y.ravel(), probabilities.ravel(), predictions.ravel()):
        print(f"  {row.tolist()} -> target={target}, probability={probability:.4f}, prediction={prediction}")
    print("\nTraining metrics:")
    print(f"  Final BCE loss: {network.loss_history[-1]:.6f}")
    for metric in ("accuracy", "precision", "recall", "f1"):
        print(f"  {metric.title()}: {metrics[metric]:.3f}")
    print("  Confusion matrix (rows=true, columns=predicted; 0, 1):")
    print(metrics["confusion_matrix"])
    return 0 if metrics["accuracy"] == 1.0 and gradient_error < 1e-5 else 1


if __name__ == "__main__":
    raise SystemExit(main())
