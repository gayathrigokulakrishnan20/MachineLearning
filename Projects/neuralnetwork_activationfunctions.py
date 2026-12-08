"""Common neural-network activation functions implemented with NumPy.

Includes sigmoid, tanh, ReLU, leaky ReLU, and numerically stable softmax,
with example outputs and plots. These functions are useful for learning and
small examples; production neural-network training generally uses a framework
that provides optimized activation functions and automatic differentiation.

Run: python "Activation Functions Complete.py"
Dependencies: numpy and matplotlib
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


class ActivationFunctions:
    """Numerically stable activation functions and selected derivatives."""

    @staticmethod
    def sigmoid(x: np.ndarray | float) -> np.ndarray:
        """Map values to (0, 1), using a stable expression for positive/negative x."""
        values = np.asarray(x, dtype=float)
        result = np.empty_like(values)
        positive = values >= 0
        result[positive] = 1.0 / (1.0 + np.exp(-values[positive]))
        exp_x = np.exp(values[~positive])
        result[~positive] = exp_x / (1.0 + exp_x)
        return result

    @staticmethod
    def sigmoid_derivative(x: np.ndarray | float) -> np.ndarray:
        """Derivative of sigmoid with respect to its input."""
        activated = ActivationFunctions.sigmoid(x)
        return activated * (1.0 - activated)

    @staticmethod
    def tanh(x: np.ndarray | float) -> np.ndarray:
        """Hyperbolic tangent; outputs values in (-1, 1)."""
        return np.tanh(np.asarray(x, dtype=float))

    @staticmethod
    def tanh_derivative(x: np.ndarray | float) -> np.ndarray:
        """Derivative of tanh with respect to its input."""
        activated = ActivationFunctions.tanh(x)
        return 1.0 - activated**2

    @staticmethod
    def relu(x: np.ndarray | float) -> np.ndarray:
        """Rectified linear unit: max(0, x)."""
        return np.maximum(0.0, np.asarray(x, dtype=float))

    @staticmethod
    def relu_derivative(x: np.ndarray | float) -> np.ndarray:
        """A common ReLU derivative convention (zero at x <= 0)."""
        return (np.asarray(x, dtype=float) > 0).astype(float)

    @staticmethod
    def leaky_relu(x: np.ndarray | float, alpha: float = 0.01) -> np.ndarray:
        """ReLU variant with a small, nonzero slope for negative inputs."""
        if alpha < 0:
            raise ValueError("alpha must be non-negative")
        values = np.asarray(x, dtype=float)
        return np.where(values > 0, values, alpha * values)

    @staticmethod
    def leaky_relu_derivative(x: np.ndarray | float, alpha: float = 0.01) -> np.ndarray:
        """Derivative of leaky ReLU (at zero, returns alpha)."""
        if alpha < 0:
            raise ValueError("alpha must be non-negative")
        return np.where(np.asarray(x, dtype=float) > 0, 1.0, alpha)

    @staticmethod
    def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
        """Convert logits to probabilities that sum to one along ``axis``."""
        values = np.asarray(x, dtype=float)
        if values.ndim == 0:
            raise ValueError("softmax requires an array with at least one dimension")
        shifted = values - np.max(values, axis=axis, keepdims=True)
        exponentials = np.exp(shifted)
        return exponentials / np.sum(exponentials, axis=axis, keepdims=True)

    @staticmethod
    def softmax_jacobian(probabilities: np.ndarray) -> np.ndarray:
        """Return the Jacobian matrix for one vector of softmax probabilities."""
        probabilities = np.asarray(probabilities, dtype=float)
        if probabilities.ndim != 1:
            raise ValueError("softmax_jacobian expects a one-dimensional probability vector")
        return np.diag(probabilities) - np.outer(probabilities, probabilities)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot and demonstrate common activation functions.")
    parser.add_argument("--no-show", action="store_true", help="Save plots without opening windows.")
    args = parser.parse_args()

    activations = ActivationFunctions()
    x = np.linspace(-8, 8, 500)

    functions = [
        ("Sigmoid", activations.sigmoid(x), (0, 1)),
        ("Tanh", activations.tanh(x), (-1, 1)),
        ("ReLU", activations.relu(x), None),
        ("Leaky ReLU (alpha=0.1)", activations.leaky_relu(x, alpha=0.1), None),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, (name, values, y_limits) in zip(axes.flat, functions):
        ax.plot(x, values, linewidth=2)
        ax.axhline(0, color="black", linewidth=0.7)
        ax.axvline(0, color="black", linewidth=0.7)
        ax.set(title=name, xlabel="Input", ylabel="Output")
        if y_limits:
            ax.set_ylim(*y_limits)
        ax.grid(True, alpha=0.3)
    fig.suptitle("Activation function curves")
    fig.tight_layout()
    if args.no_show:
        fig.savefig(Path(__file__).with_name("activation_function_curves.png"), dpi=150)
    else:
        plt.show()

    # Softmax operates across a set of logits (class scores) and returns a
    # probability distribution. Subtracting max(logits) avoids overflow.
    logits = np.array([2.0, 1.0, 0.5])
    probabilities = activations.softmax(logits)
    print("Softmax example")
    for class_index, probability in enumerate(probabilities):
        print(f"  Class {class_index}: {probability:.4f}")
    print(f"Probability sum: {probabilities.sum():.4f}")
    print("\nSigmoid(5000) remains finite:", activations.sigmoid(5000.0).item())

    plt.figure(figsize=(6, 4))
    plt.bar(["Class 0", "Class 1", "Class 2"], probabilities, color="#4267B2")
    plt.ylim(0, 1)
    plt.ylabel("Probability")
    plt.title("Softmax probabilities")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    if args.no_show:
        plt.savefig(Path(__file__).with_name("softmax_probabilities.png"), dpi=150)
    else:
        plt.show()


if __name__ == "__main__":
    main()
