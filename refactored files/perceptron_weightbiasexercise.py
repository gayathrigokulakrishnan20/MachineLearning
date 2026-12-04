"""A small, class-based perceptron decision exercise.

The inputs represent good weather, an available vehicle, and having money.
Weights are (1, 1, 3), and the weighted sum must reach threshold 5 to decide
to go out. Run with ``python Perceptron_Weight_Bias_Exercise.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


@dataclass
class PerceptronDecisionMaker:
    """Compute a binary perceptron decision from three boolean inputs."""

    weights: tuple[float, float, float] = (1.0, 1.0, 3.0)
    threshold: float = 5.0

    def __post_init__(self) -> None:
        if len(self.weights) != 3:
            raise ValueError("exactly three weights are required")

    @property
    def bias(self) -> float:
        """Return the additive perceptron bias equivalent to the threshold."""
        return -self.threshold

    @staticmethod
    def _validate_inputs(weather: bool, vehicle: bool, money: bool) -> tuple[int, int, int]:
        values = (weather, vehicle, money)
        if any(not isinstance(value, bool) for value in values):
            raise TypeError("weather, vehicle, and money must each be bool values")
        return tuple(int(value) for value in values)

    def weighted_sum(self, weather: bool, vehicle: bool, money: bool) -> float:
        """Calculate wÂ·x without applying the decision threshold."""
        inputs = self._validate_inputs(weather, vehicle, money)
        return sum(weight * value for weight, value in zip(self.weights, inputs))

    def net_input(self, weather: bool, vehicle: bool, money: bool) -> float:
        """Return wÂ·x + b, where bias is the negative threshold."""
        return self.weighted_sum(weather, vehicle, money) + self.bias

    def predict(self, weather: bool, vehicle: bool, money: bool) -> bool:
        """Return True when the weighted sum reaches the configured threshold."""
        return self.net_input(weather, vehicle, money) >= 0.0

    def explain(self, weather: bool, vehicle: bool, money: bool) -> str:
        """Format the inputs and arithmetic used for one decision."""
        score = self.weighted_sum(weather, vehicle, money)
        decision = self.predict(weather, vehicle, money)
        return (
            f"Inputs (weather, vehicle, money): ({weather}, {vehicle}, {money})\n"
            f"Weighted sum: {score:g} | Threshold: {self.threshold:g} | Bias: {self.bias:g}\n"
            f"Decision: {'Go out' if decision else 'Stay in'} ({decision})"
        )


def main(argv: Sequence[str] | None = None) -> int:
    del argv  # This fixed exercise has no command-line options.
    perceptron = PerceptronDecisionMaker()
    # Match the concrete input values in the notebook's executable example.
    print(perceptron.explain(weather=False, vehicle=True, money=False))
    print("\nAll conditions true:")
    print(perceptron.explain(weather=True, vehicle=True, money=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
