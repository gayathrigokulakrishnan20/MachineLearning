"""Companion exercise: compare three tree models, optionally including XGBoost."""
from sklearn.datasets import make_classification
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier

X, y = make_classification(n_samples=600, n_features=12, n_informative=6,
                           weights=[0.8, 0.2], random_state=42)
cv = StratifiedKFold(5, shuffle=True, random_state=42)
models = {
    "Single tree": DecisionTreeClassifier(random_state=42),
    "Random forest": RandomForestClassifier(n_estimators=60, random_state=42),
    "Gradient boosting": GradientBoostingClassifier(n_estimators=60, random_state=42),
}
try:
    from xgboost import XGBClassifier
except ImportError:
    print("Optional: install xgboost to include XGBClassifier.")
else:
    models["XGBoost"] = XGBClassifier(n_estimators=60, max_depth=3,
                                      random_state=42, n_jobs=1)
for name, model in models.items():
    scores = cross_val_score(model, X, y, scoring="f1", cv=cv)
    print(f"{name}: mean F1 = {scores.mean():.3f}, SD = {scores.std():.3f}")
