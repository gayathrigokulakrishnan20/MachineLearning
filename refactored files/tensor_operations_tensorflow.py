"""Class-based versions of the TensorFlow graph examples in the notebook.

Run with::

    python Assignment_TensorFlow.py

When TensorFlow is installed, the examples use its TensorFlow 1.x compatibility
graph/session API. Otherwise, NumPy runs equivalent operations so the examples
remain executable. This notebook demonstrates tensor operations, not a trained
predictive model, so classification/regression metrics do not apply.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class TensorFlowExampleResults:
    """Outputs from each graph-operation example."""

    addition: int
    subtraction: int
    greeting: str
    linear_values: list[int]
    backend: str


class TensorFlowBasicsExamples:
    """Run the notebook's constant, string, variable, and placeholder examples."""

    def __init__(self, left: int = 12, right: int = 24, slope: int = 5, intercept: int = 5):
        self.left = left
        self.right = right
        self.slope = slope
        self.intercept = intercept

    def run(self) -> TensorFlowExampleResults:
        """Execute all examples with TensorFlow when available, else NumPy."""
        try:
            import tensorflow as tf
        except ImportError:
            return self._run_numpy()
        return self._run_tensorflow(tf)

    def _run_numpy(self) -> TensorFlowExampleResults:
        left = np.asarray(self.left, dtype=np.int32)
        right = np.asarray(self.right, dtype=np.int32)
        x = np.asarray([1, 2, 3, 4, 5], dtype=np.int32)
        return TensorFlowExampleResults(
            addition=int(np.add(left, right)),
            subtraction=int(np.subtract(right, left)),
            greeting="Hello World",
            linear_values=(self.slope * x + self.intercept).tolist(),
            backend="NumPy fallback (TensorFlow is not installed)",
        )

    def _run_tensorflow(self, tf: Any) -> TensorFlowExampleResults:
        # This compatibility mode reproduces the notebook's TF1 placeholders
        # and sessions. It is safe here because this standalone example creates
        # no TensorFlow tensors before entering graph mode.
        tf.compat.v1.disable_v2_behavior()
        graph = tf.Graph()
        with graph.as_default():
            left = tf.constant(self.left, dtype=tf.int32)
            right = tf.constant(self.right, dtype=tf.int32)
            addition = tf.add(left, right)
            subtraction = tf.subtract(right, left)
            greeting = tf.constant("Hello") + tf.constant(" World")

            x = tf.compat.v1.placeholder(tf.int32, shape=[None], name="input_values")
            slope = tf.compat.v1.Variable([self.slope], dtype=tf.int32, name="slope")
            intercept = tf.compat.v1.Variable([self.intercept], dtype=tf.int32, name="intercept")
            linear_values = slope * x + intercept
            initializer = tf.compat.v1.global_variables_initializer()

        with tf.compat.v1.Session(graph=graph) as session:
            session.run(initializer)
            add_value, subtract_value, greeting_value, linear_value = session.run(
                [addition, subtraction, greeting, linear_values],
                feed_dict={x: [1, 2, 3, 4, 5]},
            )
        return TensorFlowExampleResults(
            addition=int(add_value),
            subtraction=int(subtract_value),
            greeting=greeting_value.decode("utf-8") if isinstance(greeting_value, bytes) else str(greeting_value),
            linear_values=np.asarray(linear_value).reshape(-1).astype(int).tolist(),
            backend=f"TensorFlow {tf.__version__} (compat.v1 graph/session)",
        )

    @staticmethod
    def validate(results: TensorFlowExampleResults) -> dict[str, bool]:
        """Check results against the notebook's expected example values."""
        return {
            "addition is 36": results.addition == 36,
            "subtraction is 12": results.subtraction == 12,
            "string concatenation is correct": results.greeting == "Hello World",
            "placeholder expression is [10, 15, 20, 25, 30]": results.linear_values == [10, 15, 20, 25, 30],
        }


def main() -> int:
    examples = TensorFlowBasicsExamples()
    results = examples.run()
    validations = examples.validate(results)

    print(f"Backend: {results.backend}")
    print("Addition (12 + 24):", results.addition)
    print("Subtraction (24 - 12):", results.subtraction)
    print("String concatenation:", results.greeting)
    print("Linear expression (5 * x + 5), x=[1, 2, 3, 4, 5]:", results.linear_values)
    print("\nExample checks:")
    for name, passed in validations.items():
        print(f"  {'PASS' if passed else 'FAIL'}: {name}")
    return 0 if all(validations.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
