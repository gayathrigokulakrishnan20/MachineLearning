"""Forecast monthly airline passengers with an LSTM sequence model.

Run from this directory::

    python AI_Assignment_LSTM_Model.py

The script reads the bundled ``airline-passengers.csv`` (or accepts ``--csv``).
TensorFlow runs the assignment's stacked LSTM when installed. Otherwise a
scikit-learn neural network provides a runnable sequence-regression fallback.

Dependencies: NumPy, pandas, scikit-learn; TensorFlow is optional.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import MinMaxScaler

try:
    from tensorflow.keras import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
except ImportError:
    Sequential = None  # type: ignore[assignment,misc]
    LSTM = Dense = Dropout = None  # type: ignore[assignment,misc]


class AirlinePassengerForecaster:
    """Fit a sequence model to monthly passenger counts."""

    def __init__(self, window_size: int = 12, train_fraction: float = 0.8, random_state: int = 42) -> None:
        if window_size < 1:
            raise ValueError("window_size must be a positive integer")
        if not 0.5 <= train_fraction < 1:
            raise ValueError("train_fraction must be in [0.5, 1)")
        self.window_size = window_size
        self.train_fraction = train_fraction
        self.random_state = random_state
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.model = None
        self.backend = "TensorFlow LSTM" if Sequential is not None else "scikit-learn MLP fallback"

    @staticmethod
    def load_data(csv_path: Optional[str | Path] = None) -> np.ndarray:
        """Read the passenger-count column from a CSV, including the bundled file."""
        path = Path(csv_path) if csv_path else Path(__file__).resolve().parent / 'data' / 'airline-passengers.csv'
        if not path.is_file():
            raise FileNotFoundError(f"Passenger CSV not found: {path}")
        frame = pd.read_csv(path)
        if "Passengers" not in frame.columns:
            # The bundled CSV is double-quoted as one field per row. Parse that
            # format explicitly instead of failing on its malformed header.
            with path.open("r", newline="", encoding="utf-8-sig") as handle:
                rows = list(csv.reader(handle))
            if not rows or len(rows[0]) != 1 or "," not in rows[0][0]:
                raise ValueError("CSV must contain a 'Passengers' column")
            values = []
            for row in rows[1:]:
                if not row:
                    continue
                fields = [field.strip().strip('"') for field in row[0].split(",")]
                if len(fields) != 2:
                    raise ValueError("Could not parse passenger count row")
                values.append(float(fields[1]))
            series = np.asarray(values, dtype=np.float32)
        else:
            series = pd.to_numeric(frame["Passengers"], errors="raise").to_numpy(dtype=np.float32)
        if series.ndim != 1 or series.size < 2:
            raise ValueError("passenger series must contain at least two values")
        if not np.isfinite(series).all():
            raise ValueError("passenger series must contain only finite values")
        return series.reshape(-1, 1)

    def _make_sequences(self, scaled: np.ndarray, start_target: int, stop_target: int) -> tuple[np.ndarray, np.ndarray]:
        sequences, targets = [], []
        for target_index in range(start_target, stop_target):
            if target_index < self.window_size:
                continue
            sequences.append(scaled[target_index - self.window_size : target_index, 0])
            targets.append(scaled[target_index, 0])
        if not sequences:
            raise ValueError("not enough observations for the selected window and split")
        return np.asarray(sequences, dtype=np.float32), np.asarray(targets, dtype=np.float32)

    def fit(self, series: np.ndarray, epochs: int = 100, batch_size: int = 32) -> "AirlinePassengerForecaster":
        """Fit on the earlier portion of the series and reserve its tail for testing."""
        values = np.asarray(series, dtype=np.float32).reshape(-1, 1)
        if values.shape[0] <= self.window_size + 1 or not np.isfinite(values).all():
            raise ValueError("series must be finite and longer than window_size + 1")
        if epochs < 1 or batch_size < 1:
            raise ValueError("epochs and batch_size must be positive")

        split_at = int(len(values) * self.train_fraction)
        if split_at <= self.window_size or split_at >= len(values):
            raise ValueError("series is too short for the requested train/test split")
        self.scaler.fit(values[:split_at])
        scaled = self.scaler.transform(values)
        x_train, y_train = self._make_sequences(scaled, self.window_size, split_at)
        x_test, y_test = self._make_sequences(scaled, split_at, len(scaled))

        if Sequential is not None:
            x_train_lstm = x_train.reshape(-1, self.window_size, 1)
            self.model = Sequential(
                [
                    LSTM(30, activation="relu", return_sequences=True, input_shape=(self.window_size, 1)),
                    Dropout(0.2),
                    LSTM(40, activation="relu", return_sequences=True),
                    Dropout(0.3),
                    LSTM(50, activation="relu", return_sequences=True),
                    Dropout(0.4),
                    LSTM(70),
                    Dropout(0.5),
                    Dense(1),
                ]
            )
            self.model.compile(optimizer="adam", loss="mean_squared_error")
            self.model.fit(x_train_lstm, y_train, epochs=epochs, batch_size=batch_size, verbose=0)
        else:
            self.model = MLPRegressor(
                hidden_layer_sizes=(70,),
                activation="relu",
                solver="adam",
                batch_size=min(batch_size, len(x_train)),
                max_iter=epochs,
                random_state=self.random_state,
                early_stopping=False,
            )
            self.model.fit(x_train, y_train)

        self._x_test = x_test
        self._y_test = y_test
        self._test_start = split_at
        return self

    def predict(self, sequences: np.ndarray) -> np.ndarray:
        """Predict scaled targets for rows of lagged observations."""
        if self.model is None:
            raise RuntimeError("call fit() before predict()")
        x = np.asarray(sequences, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != self.window_size:
            raise ValueError(f"sequences must have shape (n, {self.window_size})")
        if Sequential is not None:
            x = x.reshape(-1, self.window_size, 1)
        return np.asarray(self.model.predict(x, verbose=0) if Sequential is not None else self.model.predict(x)).reshape(-1)

    def evaluate(self) -> dict[str, object]:
        """Return test predictions and errors in the original passenger units."""
        if not hasattr(self, "_x_test"):
            raise RuntimeError("call fit() before evaluate()")
        predicted_scaled = self.predict(self._x_test)
        actual = self.scaler.inverse_transform(self._y_test.reshape(-1, 1)).ravel()
        predicted = self.scaler.inverse_transform(predicted_scaled.reshape(-1, 1)).ravel()
        return {
            "actual": actual,
            "predicted": predicted,
            "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
            "mae": float(mean_absolute_error(actual, predicted)),
            "test_start_index": self._test_start,
        }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", help="path to a passenger CSV with a Passengers column")
    parser.add_argument("--window", type=int, default=12, help="number of previous months per prediction")
    parser.add_argument("--epochs", type=int, default=100, help="training epochs/iterations")
    args = parser.parse_args(argv)

    series = AirlinePassengerForecaster.load_data(args.csv)
    forecaster = AirlinePassengerForecaster(window_size=args.window).fit(series, epochs=args.epochs)
    results = forecaster.evaluate()
    print(f"Dataset: {args.csv or Path(__file__).resolve().parent / 'data' / 'airline-passengers.csv'}")
    print(f"Monthly observations: {len(series)} | Window: {args.window} months | Backend: {forecaster.backend}")
    print(f"Test RMSE: {results['rmse']:.2f} passengers")
    print(f"Test MAE:  {results['mae']:.2f} passengers")
    print("\nActual and predicted passenger counts (test period):")
    for actual, predicted in zip(results["actual"], results["predicted"]):
        print(f"  actual={actual:7.1f}  predicted={predicted:7.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
