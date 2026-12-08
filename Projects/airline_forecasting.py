"""Shared data, metrics, and model classes for airline forecasting examples."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import MinMaxScaler

try:
    from tensorflow.keras import Sequential
    from tensorflow.keras.layers import Dense, LSTM, SimpleRNN, Dropout
except ImportError:
    Sequential = None  # type: ignore[assignment,misc]
    Dense = LSTM = SimpleRNN = Dropout = None  # type: ignore[assignment,misc]


def load_passengers(csv_path: Optional[str | Path] = None) -> np.ndarray:
    """Load monthly passenger counts, including the repository's quoted CSV."""
    path = Path(csv_path) if csv_path else Path(__file__).resolve().parent / 'data' / 'airline-passengers.csv'
    if not path.is_file():
        raise FileNotFoundError(f"Passenger CSV not found: {path}")
    frame = pd.read_csv(path)
    if "Passengers" in frame.columns:
        values = pd.to_numeric(frame["Passengers"], errors="raise").to_numpy(dtype=np.float32)
    else:
        with path.open("r", newline="", encoding="utf-8-sig") as handle:
            rows = list(csv.reader(handle))
        if not rows or len(rows[0]) != 1 or "," not in rows[0][0]:
            raise ValueError("CSV must contain a 'Passengers' column")
        parsed = []
        for row in rows[1:]:
            if row:
                parts = [part.strip().strip('"') for part in row[0].split(",")]
                if len(parts) != 2:
                    raise ValueError("Could not parse passenger count row")
                parsed.append(float(parts[1]))
        values = np.asarray(parsed, dtype=np.float32)
    if values.size < 20 or not np.isfinite(values).all():
        raise ValueError("passenger series must have at least 20 finite observations")
    return values.reshape(-1, 1)


def make_split(series: np.ndarray, window: int, train_fraction: float):
    """Scale on train only and build chronological windows across the split."""
    values = np.asarray(series, dtype=np.float32).reshape(-1, 1)
    if window < 1 or len(values) <= window + 1:
        raise ValueError("series must be longer than the selected window")
    if not 0.5 <= train_fraction < 1:
        raise ValueError("train_fraction must be in [0.5, 1)")
    boundary = int(len(values) * train_fraction)
    if boundary <= window or boundary >= len(values):
        raise ValueError("series is too short for this train/test split")
    scaler = MinMaxScaler()
    scaler.fit(values[:boundary])
    scaled = scaler.transform(values).ravel()
    x, y = [], []
    for target in range(window, len(scaled)):
        x.append(scaled[target - window : target])
        y.append(scaled[target])
    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    train_mask = np.arange(window, len(scaled)) < boundary
    return scaler, x[train_mask], y[train_mask], x[~train_mask], y[~train_mask]


def forecast_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    actual = np.asarray(actual, dtype=np.float64).ravel()
    predicted = np.asarray(predicted, dtype=np.float64).ravel()
    nonzero = np.abs(actual) > 1e-12
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "mse": float(mean_squared_error(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "mape": float(np.mean(np.abs((actual[nonzero] - predicted[nonzero]) / actual[nonzero])) * 100),
        "r2": float(r2_score(actual, predicted)),
    }


class _NumpySimpleRNN:
    """Small tanh SimpleRNN trained with backpropagation through time and Adam."""

    def __init__(self, hidden_units: int = 50, random_state: int = 42):
        self.hidden_units = hidden_units
        self.random_state = random_state

    def fit(self, sequences: np.ndarray, targets: np.ndarray, epochs: int, batch_size: int):
        rng = np.random.default_rng(self.random_state)
        h = self.hidden_units
        scale_in = np.sqrt(2.0 / (sequences.shape[2] + h))
        scale_rec = np.sqrt(1.0 / h)
        self.parameters = {
            "wx": rng.normal(0, scale_in, (sequences.shape[2], h)).astype(np.float32),
            "wh": rng.normal(0, scale_rec, (h, h)).astype(np.float32),
            "bh": np.zeros(h, dtype=np.float32),
            "wy": rng.normal(0, np.sqrt(1.0 / h), (h, 1)).astype(np.float32),
            "by": np.zeros(1, dtype=np.float32),
        }
        first = {key: np.zeros_like(value) for key, value in self.parameters.items()}
        second = {key: np.zeros_like(value) for key, value in self.parameters.items()}
        step = 0
        for _ in range(epochs):
            order = rng.permutation(len(sequences))
            for start in range(0, len(order), batch_size):
                indices = order[start : start + batch_size]
                x = sequences[indices]
                y = targets[indices].reshape(-1, 1)
                batch = len(indices)
                states = [np.zeros((batch, h), dtype=np.float32)]
                for time_index in range(x.shape[1]):
                    states.append(np.tanh(states[-1] @ self.parameters["wh"] + x[:, time_index] @ self.parameters["wx"] + self.parameters["bh"]))
                error = (states[-1] @ self.parameters["wy"] + self.parameters["by"] - y) * (2.0 / batch)
                gradients = {key: np.zeros_like(value) for key, value in self.parameters.items()}
                gradients["wy"] = states[-1].T @ error
                gradients["by"] = error.sum(axis=0)
                hidden_gradient = error @ self.parameters["wy"].T
                for time_index in range(x.shape[1] - 1, -1, -1):
                    preactivation_gradient = hidden_gradient * (1.0 - states[time_index + 1] ** 2)
                    gradients["wx"] += x[:, time_index].T @ preactivation_gradient
                    gradients["wh"] += states[time_index].T @ preactivation_gradient
                    gradients["bh"] += preactivation_gradient.sum(axis=0)
                    hidden_gradient = preactivation_gradient @ self.parameters["wh"].T

                norm = np.sqrt(sum(float(np.sum(grad * grad)) for grad in gradients.values()))
                if norm > 5.0:
                    gradients = {key: grad * (5.0 / norm) for key, grad in gradients.items()}
                step += 1
                for key, grad in gradients.items():
                    first[key] = 0.9 * first[key] + 0.1 * grad
                    second[key] = 0.999 * second[key] + 0.001 * (grad * grad)
                    m_hat = first[key] / (1.0 - 0.9**step)
                    v_hat = second[key] / (1.0 - 0.999**step)
                    self.parameters[key] -= 0.001 * m_hat / (np.sqrt(v_hat) + 1e-8)
        return self

    def predict(self, sequences: np.ndarray) -> np.ndarray:
        states = np.zeros((len(sequences), self.hidden_units), dtype=np.float32)
        for time_index in range(sequences.shape[1]):
            states = np.tanh(states @ self.parameters["wh"] + sequences[:, time_index] @ self.parameters["wx"] + self.parameters["bh"])
        return (states @ self.parameters["wy"] + self.parameters["by"]).ravel()


class _SequenceForecaster:
    kind = ""
    backend_name = ""

    def __init__(self, window: int = 12, train_fraction: float = 0.8, random_state: int = 42):
        self.window = window
        self.train_fraction = train_fraction
        self.random_state = random_state
        self.scaler = None
        self.model = None
        if Sequential is not None:
            self.backend = "TensorFlow / Keras"
        else:
            self.backend = "NumPy SimpleRNN" if self.kind == "rnn" else "scikit-learn MLP fallback"

    def fit(self, series: np.ndarray, epochs: int = 100, batch_size: int = 32):
        if epochs < 1 or batch_size < 1:
            raise ValueError("epochs and batch_size must be positive")
        self.scaler, self.x_train, self.y_train, self.x_test, self.y_test = make_split(
            series, self.window, self.train_fraction
        )
        if Sequential is None:
            if self.kind == "rnn":
                self.model = _NumpySimpleRNN(hidden_units=50, random_state=self.random_state)
                self.model.fit(
                    self.x_train.reshape(-1, self.window, 1),
                    self.y_train,
                    epochs=epochs,
                    batch_size=batch_size,
                )
            else:
                self.model = MLPRegressor(
                    hidden_layer_sizes=(70,),
                    activation="relu",
                    solver="adam",
                    batch_size=min(batch_size, len(self.x_train)),
                    max_iter=epochs,
                    random_state=self.random_state,
                )
                self.model.fit(self.x_train, self.y_train)
        else:
            self.model = self._build_model()
            self.model.fit(
                self.x_train.reshape(-1, self.window, 1),
                self.y_train,
                epochs=epochs,
                batch_size=batch_size,
                verbose=0,
                shuffle=False,
            )
        return self

    def _build_model(self):
        raise NotImplementedError

    def predict(self, sequences: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("call fit() before predict()")
        x = np.asarray(sequences, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != self.window:
            raise ValueError(f"sequences must have shape (n, {self.window})")
        if Sequential is not None:
            return self.model.predict(x.reshape(-1, self.window, 1), verbose=0).ravel()
        if self.kind == "rnn":
            return self.model.predict(x.reshape(-1, self.window, 1))
        return self.model.predict(x).ravel()

    def evaluate(self) -> dict[str, object]:
        if self.model is None:
            raise RuntimeError("call fit() before evaluate()")
        prediction_scaled = self.predict(self.x_test)
        actual = self.scaler.inverse_transform(self.y_test.reshape(-1, 1)).ravel()
        predicted = self.scaler.inverse_transform(prediction_scaled.reshape(-1, 1)).ravel()
        return {**forecast_metrics(actual, predicted), "actual": actual, "predicted": predicted}

    def print_results(self, results: Optional[dict[str, object]] = None) -> dict[str, object]:
        """Print test metrics and return the results for further use."""
        results = results or self.evaluate()
        print(f"{self.kind.upper()} forecast results ({self.backend})")
        for metric in ("mae", "mse", "rmse", "mape", "r2"):
            print(f"{metric.upper()}: {results[metric]:.4f}")
        return results

    def plot_results(
        self,
        series: np.ndarray,
        results: Optional[dict[str, object]] = None,
        start_year: int = 1949,
    ) -> None:
        """Plot observed and predicted passenger counts over the test period."""
        if self.model is None:
            raise RuntimeError("call fit() before plot_results()")
        results = results or self.evaluate()
        values = np.asarray(series).reshape(-1)
        boundary = int(len(values) * self.train_fraction)
        test_indices = np.arange(boundary, len(values))
        dates = pd.date_range(f"{start_year}-01-01", periods=len(values), freq="MS")

        import matplotlib.pyplot as plt

        plt.figure(figsize=(12, 6))
        plt.plot(dates, values, label="Observed passengers", color="steelblue")
        plt.plot(
            dates[test_indices],
            results["predicted"],
            label="Forecast",
            color="darkorange",
        )
        plt.axvline(dates[boundary], color="gray", linestyle="--", label="Train/test split")
        plt.title(f"{self.kind.upper()} Airline Passenger Forecast")
        plt.xlabel("Month")
        plt.ylabel("Passengers")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()


class LSTMForecaster(_SequenceForecaster):
    """Stacked LSTM regressor matching the two LSTM notebook examples."""

    kind = "lstm"

    def _build_model(self):
        model = Sequential(
            [
                LSTM(30, activation="relu", return_sequences=True, input_shape=(self.window, 1)),
                Dropout(0.2),
                LSTM(40, activation="relu", return_sequences=True),
                Dropout(0.3),
                LSTM(50, activation="relu", return_sequences=True),
                Dropout(0.4),
                LSTM(70, return_sequences=False),
                Dropout(0.5),
                Dense(1),
            ]
        )
        model.compile(optimizer="adam", loss="mean_squared_error")
        return model


class SimpleRNNForecaster(_SequenceForecaster):
    """Recurrent neural network regressor using a vanilla SimpleRNN layer."""

    kind = "rnn"

    def _build_model(self):
        model = Sequential(
            [
                SimpleRNN(50, activation="tanh", input_shape=(self.window, 1)),
                Dense(1),
            ]
        )
        model.compile(optimizer="adam", loss="mean_squared_error")
        return model


def main() -> None:
    """Run a SimpleRNN forecast and display its metrics and chart."""
    series = load_passengers()
    forecaster = SimpleRNNForecaster()
    forecaster.fit(series, epochs=100, batch_size=32)
    results = forecaster.print_results()
    forecaster.plot_results(series, results)


if __name__ == "__main__":
    main()
