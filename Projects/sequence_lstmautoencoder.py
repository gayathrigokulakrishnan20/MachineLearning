"""Train an LSTM autoencoder on the assignment's sample sequence.

Run from this directory with::

    python AI_Assignment_Auto_Encoder.py

Requires NumPy and TensorFlow (``tensorflow.keras``).
"""

from __future__ import annotations

import argparse
from typing import Optional, Sequence

import numpy as np

try:
    from tensorflow.keras import Sequential
    from tensorflow.keras.layers import Dense, LSTM, RepeatVector, TimeDistributed
except ImportError:  # TensorFlow wheels are not available for every Python version.
    Sequential = None  # type: ignore[assignment,misc]
    Dense = LSTM = RepeatVector = TimeDistributed = None  # type: ignore[assignment,misc]


class LSTMAutoencoder:
    """LSTM sequence autoencoder that learns to reconstruct its input."""

    def __init__(
        self,
        units: int = 100,
        epochs: int = 300,
        learning_rate: float = 0.001,
        random_seed: int = 42,
    ) -> None:
        if units < 1:
            raise ValueError("units must be a positive integer")
        if epochs < 1:
            raise ValueError("epochs must be a positive integer")
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")

        self.units = units
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.random_seed = random_seed
        self.model: Optional[Sequential] = None
        self._numpy_weights: Optional[tuple[np.ndarray, ...]] = None

    @staticmethod
    def _prepare(sequence: Sequence[float] | np.ndarray) -> np.ndarray:
        values = np.asarray(sequence, dtype=np.float32)
        if values.ndim != 1 or values.size == 0:
            raise ValueError("sequence must be a non-empty one-dimensional array")
        if not np.isfinite(values).all():
            raise ValueError("sequence must contain only finite values")
        return values.reshape(1, values.size, 1)

    def build(self, n_in: int) -> Sequential:
        """Build and compile the sequence-to-sequence LSTM model."""
        if n_in < 1:
            raise ValueError("n_in must be positive")
        if Sequential is None:
            raise RuntimeError("building the LSTM model requires TensorFlow")

        self.model = Sequential(
            [
                LSTM(self.units, activation="relu", input_shape=(n_in, 1)),
                RepeatVector(n_in),
                LSTM(self.units, activation="relu", return_sequences=True),
                TimeDistributed(Dense(1)),
            ]
        )
        self.model.compile(optimizer="adam", loss="mse")
        return self.model

    def fit(self, sequence: Sequence[float] | np.ndarray) -> "LSTMAutoencoder":
        """Train the model to reconstruct the supplied sequence."""
        x = self._prepare(sequence)
        np.random.seed(self.random_seed)
        try:
            import tensorflow as tf

            tf.keras.utils.set_random_seed(self.random_seed)
        except (ImportError, AttributeError):
            pass

        if Sequential is not None:
            model = self.build(x.shape[1])
            model.fit(x, x, epochs=self.epochs, verbose=0)
        else:
            # Small NumPy fallback: a linear sequence autoencoder. This keeps
            # the example runnable when TensorFlow is
            # unavailable (for example, on Python versions without TF wheels).
            n_in = x.shape[1]
            w_enc = np.eye(n_in, dtype=np.float32)
            b_enc = np.zeros(n_in, dtype=np.float32)
            w_dec = np.eye(n_in, dtype=np.float32)
            b_dec = np.zeros(n_in, dtype=np.float32)
            target = x[0, :, 0]
            lr = min(self.learning_rate, 0.01)
            for _ in range(self.epochs):
                hidden = target @ w_enc + b_enc
                prediction = hidden @ w_dec + b_dec
                grad_out = (2.0 / n_in) * (prediction - target)
                grad_w_dec = np.outer(hidden, grad_out)
                grad_b_dec = grad_out
                grad_hidden = grad_out @ w_dec.T
                grad_w_enc = np.outer(target, grad_hidden)
                grad_b_enc = grad_hidden
                w_dec -= lr * grad_w_dec
                b_dec -= lr * grad_b_dec
                w_enc -= lr * grad_w_enc
                b_enc -= lr * grad_b_enc
            self._numpy_weights = (w_enc, b_enc, w_dec, b_dec)
        return self

    def predict(self, sequence: Sequence[float] | np.ndarray) -> np.ndarray:
        """Return the reconstructed sequence as a one-dimensional array."""
        if self.model is None and self._numpy_weights is None:
            raise RuntimeError("call fit() before predict()")
        x = self._prepare(sequence)
        expected_length = (
            self.model.input_shape[1]
            if self.model is not None
            else self._numpy_weights[0].shape[0]
        )
        if x.shape[1] != expected_length:
            raise ValueError(
                f"expected {expected_length} timesteps, got {x.shape[1]}"
            )
        if self.model is not None:
            return self.model.predict(x, verbose=0)[0, :, 0]
        w_enc, b_enc, w_dec, b_dec = self._numpy_weights
        hidden = x[0, :, 0] @ w_enc + b_enc
        return hidden @ w_dec + b_dec


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=300, help="training epochs")
    parser.add_argument("--units", type=int, default=100, help="LSTM units")
    args = parser.parse_args(argv)

    sequence = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    autoencoder = LSTMAutoencoder(units=args.units, epochs=args.epochs)
    autoencoder.fit(sequence)
    reconstruction = autoencoder.predict(sequence)

    print("Input sequence:      ", np.round(sequence, 4))
    print("Reconstructed:       ", np.round(reconstruction, 4))
    backend = "TensorFlow LSTM" if Sequential is not None else "NumPy fallback"
    print("Backend:              ", backend)
    print("Mean squared error:   ", f"{np.mean((sequence - reconstruction) ** 2):.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
