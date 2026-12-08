"""MLP regression assignment: predict wine alcohol content and inspect weights.

The notebook uses the classic 178-row Wine Recognition dataset, predicting
Alcohol from the other 12 numeric properties. Pass ``--csv wine.csv`` to use
that headerless 14-column file. If it is omitted, the matching built-in
scikit-learn Wine dataset is used. The regression model uses hidden layers
(6, 4), standardizes inputs using training data only, and reports regression
metrics plus learned weights and biases.

Run::

    python Wine_MLP_Assignment_AI.py
    python Wine_MLP_Assignment_AI.py --show-parameters
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class WineAlcoholMLPRegressor:
    """Fit an MLP regressor and expose its learned coefficients and biases."""

    TARGET = "Alcohol"
    CLASS_COLUMN = "WineClass"
    FEATURES = (
        "Malic acid",
        "Ash",
        "Alcalinity of ash",
        "Magnesium",
        "Total phenols",
        "Flavanoids",
        "Nonflavanoid phenols",
        "Proanthocyanins",
        "Color intensity",
        "Hue",
        "OD280/OD315 of diluted wines",
        "Proline",
    )
    RAW_COLUMNS = (CLASS_COLUMN, TARGET, *FEATURES)

    def __init__(self, test_size: float = 0.25, random_state: int = 10) -> None:
        if not 0 < test_size < 1:
            raise ValueError("test_size must be between 0 and 1")
        self.test_size = test_size
        self.random_state = random_state
        self.model = Pipeline([
            ("scaler", StandardScaler()),
            ("mlp", MLPRegressor(
                hidden_layer_sizes=(6, 4),
                activation="relu",
                solver="adam",
                batch_size=32,
                learning_rate_init=0.001,
                max_iter=2000,
                random_state=random_state,
                tol=1e-5,
            )),
        ])
        self.target_scaler = StandardScaler()

    @classmethod
    def load_data(cls, csv_path: Optional[str | Path] = None) -> tuple[pd.DataFrame, np.ndarray, str]:
        """Load supplied classic Wine CSV or the equivalent sklearn dataset."""
        if csv_path:
            path = Path(csv_path)
            if not path.is_file():
                raise FileNotFoundError(f"Wine CSV not found: {path}")
            frame = pd.read_csv(path, header=None)
            # Accept either a headerless UCI-style file or the notebook's named form.
            if str(frame.iloc[0, 0]).strip().casefold() in {"wineclass", "class", "id"}:
                frame = frame.iloc[1:].reset_index(drop=True)
            if frame.shape[1] != 14:
                raise ValueError(f"Expected 14 columns (class plus 13 measurements), found {frame.shape[1]}")
            frame.columns = cls.RAW_COLUMNS
            frame = frame.apply(pd.to_numeric, errors="coerce").dropna()
            if frame.empty:
                raise ValueError("Wine CSV contains no complete numeric rows")
            return frame.loc[:, cls.FEATURES], frame[cls.TARGET].to_numpy(dtype=float), str(path)

        dataset = load_wine(as_frame=True)
        frame = dataset.frame.rename(columns={
            "malic_acid": "Malic acid",
            "alcalinity_of_ash": "Alcalinity of ash",
            "total_phenols": "Total phenols",
            "nonflavanoid_phenols": "Nonflavanoid phenols",
            "color_intensity": "Color intensity",
            "od280/od315_of_diluted_wines": "OD280/OD315 of diluted wines",
        })
        features = frame.drop(columns=["target", "alcohol"])
        features.columns = cls.FEATURES
        return features, frame["alcohol"].to_numpy(dtype=float), "scikit-learn built-in Wine dataset"

    def fit(self, features: pd.DataFrame, target: Sequence[float]) -> "WineAlcoholMLPRegressor":
        """Split, scale, and train the 6-4 hidden-layer regression network."""
        if not isinstance(features, pd.DataFrame) or tuple(features.columns) != self.FEATURES:
            raise ValueError("features must contain the 12 expected Wine measurements in order")
        x = features.to_numpy(dtype=float)
        y = np.asarray(target, dtype=float).reshape(-1)
        if x.ndim != 2 or x.shape[0] != y.size or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("features and target must align and contain finite numeric values")
        if x.shape[0] < 12:
            raise ValueError("at least 12 wine samples are needed for a train/test split")
        x_train, x_test, y_train, y_test = train_test_split(
            x, y, test_size=self.test_size, random_state=self.random_state
        )
        # Scaling the continuous target helps the small Adam network optimize;
        # public predictions and reported metrics are transformed back to % alcohol.
        y_train_scaled = self.target_scaler.fit_transform(y_train.reshape(-1, 1)).ravel()
        self.model.fit(x_train, y_train_scaled)
        self._x_test, self._y_test = x_test, y_test
        self._train_size = len(y_train)
        return self

    def evaluate(self) -> dict[str, float | np.ndarray]:
        """Compute regression metrics on the held-out test partition."""
        if not hasattr(self, "_x_test"):
            raise RuntimeError("call fit() before evaluate()")
        predictions = self.predict(self._x_test)
        mse = mean_squared_error(self._y_test, predictions)
        return {
            "mae": mean_absolute_error(self._y_test, predictions),
            "mse": mse,
            "rmse": float(np.sqrt(mse)),
            "r2": r2_score(self._y_test, predictions),
            "predictions": predictions,
        }

    def predict(self, features: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Predict alcohol content from 12 feature values per wine."""
        values = features.loc[:, self.FEATURES].to_numpy(dtype=float) if isinstance(features, pd.DataFrame) else np.asarray(features, dtype=float)
        if values.ndim == 1:
            values = values.reshape(1, -1)
        if values.ndim != 2 or values.shape[1] != len(self.FEATURES):
            raise ValueError("features must have 12 columns")
        scaled_prediction = self.model.predict(values).reshape(-1, 1)
        return self.target_scaler.inverse_transform(scaled_prediction).ravel()

    def learned_parameters(self) -> list[dict[str, np.ndarray]]:
        """Return one weight and bias array for each adjacent network layer."""
        mlp: MLPRegressor = self.model.named_steps["mlp"]
        return [
            {"weights": weights.copy(), "biases": bias.copy()}
            for weights, bias in zip(mlp.coefs_, mlp.intercepts_)
        ]

    def parameter_summary(self) -> dict[str, object]:
        """Report dimensions and counts, including each neuron's bias term."""
        layers = self.learned_parameters()
        return {
            "layer_shapes": [(layer["weights"].shape, layer["biases"].shape) for layer in layers],
            "weight_count": sum(layer["weights"].size for layer in layers),
            "bias_count": sum(layer["biases"].size for layer in layers),
            "total_parameters": sum(layer["weights"].size + layer["biases"].size for layer in layers),
        }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", help="optional classic wine.csv file (14 columns, no header required)")
    parser.add_argument("--show-parameters", action="store_true", help="print all learned weight and bias arrays")
    args = parser.parse_args(argv)

    features, target, dataset_name = WineAlcoholMLPRegressor.load_data(args.csv)
    regressor = WineAlcoholMLPRegressor().fit(features, target)
    metrics = regressor.evaluate()
    params = regressor.parameter_summary()
    fitted_mlp: MLPRegressor = regressor.model.named_steps["mlp"]
    print(f"Dataset: {dataset_name}")
    print(f"Samples: {len(target)} | Features: {features.shape[1]} | Train: {regressor._train_size} | Test: {len(regressor._y_test)}")
    print("Network: 12 inputs -> 6 -> 4 -> 1 regression output | Adam")
    print(f"Training iterations: {fitted_mlp.n_iter_}")
    print(f"MAE: {metrics['mae']:.4f}")
    print(f"MSE: {metrics['mse']:.4f}")
    print(f"RMSE: {metrics['rmse']:.4f}")
    print(f"RÂ²: {metrics['r2']:.4f}")
    print(f"Layer (weights, biases) shapes: {params['layer_shapes']}")
    print(f"Parameters: {params['weight_count']} weights + {params['bias_count']} biases = {params['total_parameters']} total")
    if args.show_parameters:
        for index, layer in enumerate(regressor.learned_parameters(), start=1):
            print(f"\nLayer {index} weights:\n{layer['weights']}")
            print(f"Layer {index} biases:\n{layer['biases']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
