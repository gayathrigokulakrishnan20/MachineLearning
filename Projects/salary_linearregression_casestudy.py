"""Case study: predict salary from years of experience.

This notebook uses the same ``data.csv`` (YearsExperience, Salary) as the
linear regression assignment. The notebook's ``ins_data`` name was undefined;
this version consistently uses the loaded dataset. It keeps the case study's
70/30 split and random seed 1.

Run from this directory::

    python CaseStudy_LinearRegression.py
    python CaseStudy_LinearRegression.py --years 2 5 10 --plot

Dependencies: pandas, NumPy, and scikit-learn. Matplotlib is needed for --plot.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

from Assignment_LinearRegression import SalaryRegressionModel


class CaseStudySalaryRegression(SalaryRegressionModel):
    """Salary regression configured to match the case study's data split."""

    def __init__(self) -> None:
        super().__init__(test_size=0.30, random_state=1)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", help="CSV with YearsExperience and Salary columns")
    parser.add_argument("--years", type=float, nargs="+", default=[5.0], help="experience values to predict")
    parser.add_argument("--plot", action="store_true", help="save the regression plot beside this script")
    args = parser.parse_args(argv)

    data = SalaryRegressionModel.load_data(args.csv)
    regressor = CaseStudySalaryRegression().fit(data)
    metrics = regressor.evaluate()

    print(f"Dataset: {args.csv or Path(__file__).resolve().parent / 'data' / 'data.csv'}")
    print(f"Rows: {len(data)} | Training rows: {len(regressor.x_train)} | Test rows: {len(regressor.x_test)}")
    print(f"Fitted equation: Salary = {regressor.model.coef_[0]:,.2f} * YearsExperience + {regressor.model.intercept_:,.2f}")
    print("\nHeld-out test metrics:")
    print(f"  MAE:  ${metrics['mae']:,.2f}")
    print(f"  MSE:  {metrics['mse']:,.2f}")
    print(f"  RMSE: ${metrics['rmse']:,.2f}")
    print(f"  R-squared: {metrics['r2']:.4f}")
    print("\nMean-prediction baseline:")
    print(f"  MAE:  ${metrics['baseline_mae']:,.2f}")
    print(f"  RMSE: ${metrics['baseline_rmse']:,.2f}")
    print("\nExample predictions:")
    for years, salary in zip(args.years, regressor.predict(args.years)):
        print(f"  {years:g} years of experience: ${salary:,.2f}")
    if args.plot:
        plot_path = regressor.save_plot(data, Path(__file__).with_name("case_study_salary_regression.png"))
        print(f"\nPlot saved to: {plot_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
