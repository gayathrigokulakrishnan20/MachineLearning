"""Credit card fraud analysis and CART classification.

Place creditcard.csv beside this script. The file must contain a binary
`Class` column (0 = legitimate, 1 = fraud) and numeric predictor columns.

Dependencies: pip install pandas matplotlib scikit-learn imbalanced-learn
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42
DATA_PATH = Path(__file__).resolve().parent / 'data' / 'creditcard.csv'


def load_data(path: Path) -> pd.DataFrame:
    """Load and validate the transaction dataset."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}\n"
            "Download creditcard.csv and place it beside this script, or edit DATA_PATH."
        )

    data = pd.read_csv(path)
    if "Class" not in data.columns:
        raise ValueError("Expected a 'Class' target column in the CSV.")

    data = data.dropna(subset=["Class"]).copy()
    data["Class"] = data["Class"].astype(int)
    if not set(data["Class"].unique()).issubset({0, 1}):
        raise ValueError("The 'Class' column must contain only 0 (legitimate) and 1 (fraud).")
    if data["Class"].nunique() != 2:
        raise ValueError("The dataset must contain examples of both classes.")
    return data


def show_class_distribution(data: pd.DataFrame) -> None:
    """Print class counts and display the class proportions."""
    counts = data["Class"].value_counts().reindex([0, 1], fill_value=0)
    percentages = counts / counts.sum() * 100
    print("Class counts (0 = legitimate, 1 = fraud):")
    print(counts.to_string())
    print("\nClass proportions (%):")
    print(percentages.round(3).to_string())

    labels = [f"Legitimate ({percentages[0]:.2f}%)", f"Fraud ({percentages[1]:.2f}%)"]
    plt.figure(figsize=(6, 6))
    plt.pie(counts, labels=labels, colors=["orange", "red"], startangle=90)
    plt.title("Credit card transaction classes")
    plt.tight_layout()
    plt.show()


def evaluate(name: str, model: DecisionTreeClassifier, x_test, y_test) -> None:
    """Report performance on the untouched, original-distribution test set."""
    predictions = model.predict(x_test)
    print(f"\n{name} — test set results")
    print(classification_report(y_test, predictions, labels=[0, 1],
                                target_names=["legitimate", "fraud"], zero_division=0))
    ConfusionMatrixDisplay.from_predictions(
        y_test, predictions,
        labels=[0, 1],
        display_labels=["legitimate", "fraud"],
        cmap="Blues",
    )
    plt.title(f"{name}: confusion matrix")
    plt.tight_layout()
    plt.show()


def main() -> None:
    data = load_data(DATA_PATH)
    print(f"Dataset shape: {data.shape}")
    print(f"Missing values: {data.isna().sum().sum()}")
    show_class_distribution(data)

    # Use a reproducible stratified 10% sample, as in the original analysis.
    sample, _ = train_test_split(
        data,
        train_size=0.10,
        random_state=RANDOM_STATE,
        stratify=data["Class"],
    )
    print(f"\n10% sample shape: {sample.shape}")

    # Plot the first two feature columns when present; color shows the true class.
    feature_columns = [column for column in sample.columns if column != "Class"]
    if len(feature_columns) >= 2:
        sample.plot.scatter(
            x=feature_columns[0], y=feature_columns[1], c=sample["Class"],
            colormap="coolwarm", alpha=0.5, title="Transaction feature sample by class",
        )
        plt.tight_layout()
        plt.show()

    x = sample.drop(columns="Class")
    y = sample["Class"]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    print("\nTraining class counts before resampling:")
    print(y_train.value_counts().sort_index().to_string())
    print("Test class counts (kept at the original distribution):")
    print(y_test.value_counts().sort_index().to_string())

    # Baseline CART model: class imbalance is left unchanged.
    baseline = DecisionTreeClassifier(random_state=RANDOM_STATE, class_weight="balanced")
    baseline.fit(x_train, y_train)
    evaluate("Class-weighted CART baseline", baseline, x_test, y_test)

    # Optional resampling methods from the R script, implemented with imbalanced-learn.
    try:
        from imblearn.over_sampling import RandomOverSampler, SMOTE
        from imblearn.under_sampling import RandomUnderSampler
    except ImportError:
        print("\nInstall imbalanced-learn to run oversampling, undersampling, and SMOTE:")
        print("  pip install imbalanced-learn")
        return

    samplers = {
        "Random oversampling": RandomOverSampler(random_state=RANDOM_STATE),
        "Random undersampling": RandomUnderSampler(random_state=RANDOM_STATE),
        "SMOTE": SMOTE(random_state=RANDOM_STATE, k_neighbors=5),
    }

    for name, sampler in samplers.items():
        try:
            x_resampled, y_resampled = sampler.fit_resample(x_train, y_train)
        except ValueError as error:
            print(f"\nSkipping {name}: {error}")
            continue

        print(f"\n{name} training class counts:")
        print(y_resampled.value_counts().sort_index().to_string())
        model = DecisionTreeClassifier(random_state=RANDOM_STATE)
        model.fit(x_resampled, y_resampled)
        # Always evaluate against the same untouched test set for a fair comparison.
        evaluate(name, model, x_test, y_test)


if __name__ == "__main__":
    main()
