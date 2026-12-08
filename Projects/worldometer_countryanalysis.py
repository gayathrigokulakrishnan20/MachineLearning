"""Explore Worldometer country statistics with a top-country bar chart.

Run from this directory::

    python Worldometer_Country_Analysis.py
    python Worldometer_Country_Analysis.py --metric TotalDeaths --top 15

By default the script reads ``worldometer_data.csv`` beside this file,
prints a compact summary and top-country table, and saves a bar chart. The
notebook's absolute Downloads path and ``plt.bar(dataframe)`` call have been
replaced with a portable path and a valid country/metric chart.

Dependencies: pandas and matplotlib.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

import pandas as pd


class WorldometerDataExplorer:
    """Load country statistics, summarize them, and plot a selected measure."""

    DEFAULT_METRICS = ("TotalCases", "TotalDeaths", "TotalRecovered", "Population")

    def __init__(self, csv_path: Optional[str | Path] = None) -> None:
        self.csv_path = Path(csv_path) if csv_path else Path(__file__).resolve().parent / 'data' / 'worldometer_data.csv'
        self.data: Optional[pd.DataFrame] = None

    def load_data(self) -> pd.DataFrame:
        """Read the CSV and convert available count/rate fields to numbers."""
        if not self.csv_path.is_file():
            raise FileNotFoundError(f"Worldometer CSV not found: {self.csv_path}")
        frame = pd.read_csv(self.csv_path)
        if "Country/Region" not in frame.columns:
            raise ValueError("CSV must include a 'Country/Region' column")
        for column in frame.columns:
            if column not in ("Country/Region", "Continent", "WHO Region"):
                frame[column] = pd.to_numeric(frame[column], errors="coerce")
        self.data = frame
        return frame

    def summary(self) -> dict[str, object]:
        """Return record count, regions, and totals for available count fields."""
        if self.data is None:
            raise RuntimeError("call load_data() before summary()")
        totals = {}
        for column in ("Population", "TotalCases", "TotalDeaths", "TotalRecovered", "ActiveCases"):
            if column in self.data.columns:
                totals[column] = float(self.data[column].sum(min_count=1))
        return {
            "records": int(len(self.data)),
            "continents": int(self.data["Continent"].nunique(dropna=True)) if "Continent" in self.data.columns else None,
            "totals": totals,
        }

    def top_countries(self, metric: str = "TotalCases", count: int = 10) -> pd.DataFrame:
        """Get the highest countries for a numeric metric, excluding missing rows."""
        if self.data is None:
            raise RuntimeError("call load_data() before top_countries()")
        if metric not in self.data.columns:
            raise ValueError(f"metric '{metric}' is not in the data")
        if not pd.api.types.is_numeric_dtype(self.data[metric]):
            raise ValueError(f"metric '{metric}' must be numeric")
        if count < 1:
            raise ValueError("count must be positive")
        return (
            self.data[["Country/Region", metric]]
            .dropna(subset=[metric])
            .sort_values(metric, ascending=False)
            .head(count)
            .reset_index(drop=True)
        )

    def save_bar_chart(self, metric: str, count: int, output_path: str | Path) -> Path:
        """Save a horizontal bar chart of the selected top countries."""
        try:
            import matplotlib.pyplot as plt
        except ImportError as exc:
            raise RuntimeError("charting requires matplotlib") from exc
        leaders = self.top_countries(metric, count).sort_values(metric)
        path = Path(output_path)
        fig_height = max(4.5, 0.42 * len(leaders))
        fig, ax = plt.subplots(figsize=(10, fig_height))
        ax.barh(leaders["Country/Region"], leaders[metric], color="orange")
        ax.set_xlabel(metric.replace("/", " per "))
        ax.set_ylabel("Country/Region")
        ax.set_title(f"Top {len(leaders)} countries by {metric}")
        ax.grid(axis="x", alpha=0.2)
        fig.tight_layout()
        fig.savefig(path, dpi=160, bbox_inches="tight")
        plt.close(fig)
        return path


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", help="path to worldometer_data.csv")
    parser.add_argument("--metric", default="TotalCases", help="numeric column to rank")
    parser.add_argument("--top", type=int, default=10, help="number of countries in the chart")
    parser.add_argument("--output", help="chart output path (default: beside the script)")
    args = parser.parse_args(argv)

    explorer = WorldometerDataExplorer(args.csv)
    data = explorer.load_data()
    summary = explorer.summary()
    leaders = explorer.top_countries(args.metric, args.top)
    print(f"Dataset: {explorer.csv_path}")
    print(f"Rows: {summary['records']} | Continents/regions: {summary['continents']}")
    for metric, value in summary["totals"].items():
        print(f"  Sum of {metric}: {value:,.0f}")
    print(f"\nTop {len(leaders)} countries by {args.metric}:")
    print(leaders.to_string(index=False, formatters={args.metric: lambda value: f"{value:,.0f}"}))

    output = Path(args.output) if args.output else Path(__file__).with_name(f"worldometer_top_{args.metric}.png")
    chart_path = explorer.save_bar_chart(args.metric, args.top, output)
    print(f"\nBar chart saved to: {chart_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
