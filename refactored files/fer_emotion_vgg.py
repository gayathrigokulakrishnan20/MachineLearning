"""VGG19 facial-expression classifier for FER2013-style pixel CSV data.

Run from this folder with::

    python FER_Alex_VGG.py --csv icml_face_data.csv

The model trains VGG19 on the 48x48 grayscale images (replicated to three
channels). TensorFlow is required for VGG19; if unavailable, the shared FER
classifier uses an explicitly labeled scikit-learn MLP fallback. The notebook
imports VGG19 but its training cells actually define a smaller custom CNN;
this script provides both architectures through ``--architecture``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from FER_Alex_Emotion_Classifier import FEREmotionClassifier


class FERAlexVGGClassifier(FEREmotionClassifier):
    """FER classifier using VGG19 or the notebook's custom CNN architecture."""

    def __init__(
        self,
        test_size: float = 0.20,
        random_state: int = 0,
        backend: str = "auto",
        architecture: str = "vgg19",
    ) -> None:
        super().__init__(test_size=test_size, random_state=random_state, backend=backend)
        if architecture not in {"vgg19", "notebook_cnn"}:
            raise ValueError("architecture must be 'vgg19' or 'notebook_cnn'")
        self.architecture = architecture

    def _build_cnn(self):
        """Build VGG19 or the 6/16/64-filter CNN defined in the notebook."""
        from tensorflow import keras
        layers = keras.layers
        if self.architecture == "notebook_cnn":
            inputs = keras.Input(shape=self.IMAGE_SHAPE)
            x = layers.Conv2D(6, (5, 5), padding="same", activation="relu")(inputs)
            x = layers.MaxPooling2D((2, 2))(x)
            x = layers.Conv2D(16, (5, 5), padding="same", activation="relu")(x)
            x = layers.MaxPooling2D((2, 2))(x)
            x = layers.Conv2D(64, (3, 3), activation="relu")(x)
            x = layers.MaxPooling2D((2, 2))(x)
            x = layers.Flatten()(x)
            x = layers.Dense(128, activation="relu")(x)
            x = layers.Dropout(0.5)(x)
            outputs = layers.Dense(len(self.LABELS), activation="softmax")(x)
            model = keras.Model(inputs, outputs, name="fer_custom_cnn")
            model.compile(optimizer="RMSprop", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
            return model

        # VGG19 accepts three-channel input; replicate each grayscale face.
        inputs = keras.Input(shape=self.IMAGE_SHAPE)
        rgb = layers.Concatenate(axis=-1)([inputs, inputs, inputs])
        backbone = keras.applications.VGG19(
            include_top=False,
            weights=None,
            input_tensor=rgb,
        )
        x = layers.GlobalAveragePooling2D()(backbone.output)
        x = layers.Dense(256, activation="relu")(x)
        x = layers.Dropout(0.5)(x)
        outputs = layers.Dense(len(self.LABELS), activation="softmax")(x)
        model = keras.Model(inputs=inputs, outputs=outputs, name="fer_vgg19")
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=1e-4),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        return model

    def fit(
        self,
        images: np.ndarray,
        labels: Sequence[int],
        epochs: int = 50,
        batch_size: int = 16,
    ) -> "FERAlexVGGClassifier":
        """Train the selected FER architecture, using VGG notebook defaults."""
        super().fit(images, labels, epochs=epochs, batch_size=batch_size)
        if self.backend == "TensorFlow/Keras CNN":
            self.backend = f"TensorFlow/Keras {self.architecture}"
        else:
            self.backend = f"{self.backend}; requested architecture={self.architecture}"
        return self

    def evaluate(self) -> dict[str, object]:
        """Use shared metrics while preserving CNN prediction dispatch."""
        if self.backend.startswith("TensorFlow/Keras "):
            # The shared base class checks for the exact CNN backend label.
            original_backend = self.backend
            self.backend = "TensorFlow/Keras CNN"
            try:
                return super().evaluate()
            finally:
                self.backend = original_backend
        return super().evaluate()

    def predict(self, images: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Predict FER labels and probabilities through the shared class API."""
        if self.backend.startswith("TensorFlow/Keras "):
            original_backend = self.backend
            self.backend = "TensorFlow/Keras CNN"
            try:
                return super().predict(images)
            finally:
                self.backend = original_backend
        return super().predict(images)


def main(argv: Optional[Sequence[str]] = None) -> int:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=script_dir / "icml_face_data.csv", help="FER2013/ICML pixel CSV")
    parser.add_argument("--backend", choices=("auto", "cnn", "mlp"), default="auto")
    parser.add_argument("--architecture", choices=("vgg19", "notebook_cnn"), default="vgg19")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args(argv)

    images, labels = FEREmotionClassifier.load_data(args.csv)
    classifier = FERAlexVGGClassifier(
        backend=args.backend,
        architecture=args.architecture,
    ).fit(images, labels, epochs=args.epochs, batch_size=args.batch_size)
    metrics = classifier.evaluate()
    counts = {
        FEREmotionClassifier.LABELS[label]: int(count)
        for label, count in zip(*np.unique(labels, return_counts=True))
    }
    print(f"Dataset: {args.csv}")
    print(f"Images: {len(labels):,} | Shape: {FEREmotionClassifier.IMAGE_SHAPE} | Class counts: {counts}")
    print(f"Architecture: {args.architecture} | Backend: {classifier.backend}")
    print(f"Train rows: {classifier._train_size:,} | Test rows: {len(classifier._y_test):,}")
    for key in ("accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1", "roc_auc_ovr_macro"):
        print(f"{key.replace('_', ' ').title()}: {metrics[key]:.4f}")
    print("Confusion matrix (rows=true, columns=predicted; FER class order):")
    print(metrics["confusion_matrix"])
    print("Classification report:")
    print(metrics["classification_report"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
