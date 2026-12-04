"""Train and evaluate a Keras RNN sentiment classifier on the IMDB dataset.

Install the dependencies in an environment supported by TensorFlow:
    pip install tensorflow scikit-learn matplotlib

The first run downloads the IMDB dataset through Keras and caches it locally.
"""

import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from tensorflow.keras.datasets import imdb
from tensorflow.keras.layers import Dense, Embedding, SimpleRNN
from tensorflow.keras.models import Sequential
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.callbacks import EarlyStopping


SEED = 13
VOCAB_SIZE = 15_000
MAX_SEQUENCE_LENGTH = 130
BATCH_SIZE = 128
EPOCHS = 5


def plot_training_history(history) -> None:
    """Plot training/validation accuracy and loss by epoch."""
    epochs = range(1, len(history.history["loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(epochs, history.history["accuracy"], label="Training")
    axes[0].plot(epochs, history.history["val_accuracy"], label="Validation")
    axes[0].set(title="Accuracy", xlabel="Epoch", ylabel="Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, history.history["loss"], label="Training")
    axes[1].plot(epochs, history.history["val_loss"], label="Validation")
    axes[1].set(title="Loss", xlabel="Epoch", ylabel="Binary cross-entropy")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    plt.show()


def main() -> None:
    tf.keras.utils.set_random_seed(SEED)

    # Keep the official test partition untouched during training and validation.
    (x_train_raw, y_train), (x_test_raw, y_test) = imdb.load_data(num_words=VOCAB_SIZE)
    x_train = pad_sequences(x_train_raw, maxlen=MAX_SEQUENCE_LENGTH, padding="pre", truncating="pre")
    x_test = pad_sequences(x_test_raw, maxlen=MAX_SEQUENCE_LENGTH, padding="pre", truncating="pre")
    y_train = np.asarray(y_train, dtype=np.int32)
    y_test = np.asarray(y_test, dtype=np.int32)

    print(f"Train reviews: {x_train.shape[0]:,}; test reviews: {x_test.shape[0]:,}")
    print(f"Padded review shape: {x_train.shape[1]} tokens")
    print("Training class counts (0=negative, 1=positive):", np.bincount(y_train))

    model = Sequential(
        [
            Embedding(input_dim=VOCAB_SIZE, output_dim=32, mask_zero=True),
            SimpleRNN(16, activation="tanh"),
            Dense(1, activation="sigmoid"),
        ],
        name="imdb_sentiment_rnn",
    )
    model.compile(
        optimizer="rmsprop",
        loss="binary_crossentropy",
        metrics=[tf.keras.metrics.BinaryAccuracy(name="accuracy")],
    )
    model.summary()

    early_stopping = EarlyStopping(
        monitor="val_loss", patience=1, restore_best_weights=True
    )
    history = model.fit(
        x_train,
        y_train,
        validation_split=0.20,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[early_stopping],
        verbose=1,
    )

    test_loss, test_accuracy = model.evaluate(x_test, y_test, batch_size=BATCH_SIZE, verbose=0)
    probabilities = model.predict(x_test, batch_size=BATCH_SIZE, verbose=0).ravel()
    predictions = (probabilities >= 0.5).astype(np.int32)

    print("\nHeld-out test metrics")
    print(f"Loss:      {test_loss:.4f}")
    print(f"Accuracy:  {test_accuracy:.4f}")
    print(f"Precision: {precision_score(y_test, predictions, zero_division=0):.4f}")
    print(f"Recall:    {recall_score(y_test, predictions, zero_division=0):.4f}")
    print(f"F1 score:  {f1_score(y_test, predictions, zero_division=0):.4f}")
    print(f"ROC AUC:   {roc_auc_score(y_test, probabilities):.4f}")
    print("\nClassification report:")
    print(classification_report(
        y_test, predictions,
        labels=[0, 1],
        target_names=["negative", "positive"],
        zero_division=0,
    ))
    print("Confusion matrix (rows=true, columns=predicted):")
    print(confusion_matrix(y_test, predictions, labels=[0, 1]))

    plot_training_history(history)
    ConfusionMatrixDisplay.from_predictions(
        y_test,
        predictions,
        labels=[0, 1],
        display_labels=["negative", "positive"],
        cmap="Blues",
        values_format="d",
    )
    plt.title("IMDB sentiment: held-out test set")
    plt.tight_layout()
    plt.show()

    model.save("imdb_sentiment_rnn.keras")
    print("\nSaved trained model to imdb_sentiment_rnn.keras")


if __name__ == "__main__":
    main()
