"""Companion exercise: make interactions, then select features inside each fold."""
from sklearn.datasets import make_classification
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

X, y = make_classification(n_samples=500, n_features=10, n_informative=4,
                           random_state=42)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for k in (10, "all"):
    pipeline = make_pipeline(
        PolynomialFeatures(2, interaction_only=True, include_bias=False),
        SelectKBest(f_classif, k=k),
        StandardScaler(),
        LogisticRegression(max_iter=1000),
    )
    scores = cross_val_score(pipeline, X, y, scoring="f1", cv=cv)
    print(f"Features kept: {k}; mean validation F1: {scores.mean():.3f}")
