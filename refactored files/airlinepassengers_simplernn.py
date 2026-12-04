"""Run a vanilla SimpleRNN airline passenger forecasting example."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

from airline_forecasting import SimpleRNNForecaster, load_passengers


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", help="passenger CSV path")
    parser.add_argument("--window", type=int, default=12, help="months of history per forecast")
    parser.add_argument("--epochs", type=int, default=150)
    args = parser.parse_args(argv)

    series = load_passengers(args.csv)
    forecaster = SimpleRNNForecaster(window=args.window).fit(series, epochs=args.epochs)
    results = forecaster.evaluate()
    print(f"Dataset: {args.csv or Path(__file__).resolve().parent / 'data' / 'airline-passengers.csv'}")
    print(f"Model: SimpleRNN (50 tanh units) | Backend: {forecaster.backend}")
    print(f"Observations: {len(series)} | Train fraction: {forecaster.train_fraction:.0%} | Window: {args.window}")
    print("Forecast metrics on chronological holdout:")
    for metric in ("mae", "mse", "rmse", "mape", "r2"):
        suffix = "%" if metric == "mape" else " passengers" if metric in ("mae", "rmse") else ""
        print(f"  {metric.upper()}: {results[metric]:.4f}{suffix}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
