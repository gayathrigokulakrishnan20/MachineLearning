"""Companion exercise: compare two models on the same five folds."""
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = make_classification(n_samples=600, n_features=10, weights=[0.8, 0.2],
                           random_state=42)
folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y))
for model in (LogisticRegression(), KNeighborsClassifier(n_neighbors=7)):
    pipeline = make_pipeline(StandardScaler(), model)
    scores = cross_val_score(pipeline, X, y, cv=folds, scoring="f1")
    print(type(model).__name__, scores.round(3))
    print(f"Mean F1: {scores.mean():.3f}, fold standard deviation: {scores.std():.3f}")
