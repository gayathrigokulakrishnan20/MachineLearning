"""Companion exercise: two searches on the same folds, then one final test."""
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV,
                                     StratifiedKFold, train_test_split)

X, y = make_classification(n_samples=500, weights=[0.8, 0.2], random_state=42)
xt, xv, yt, yv = train_test_split(X, y, stratify=y, test_size=0.2, random_state=42)
cv = StratifiedKFold(4, shuffle=True, random_state=42)
params = {"max_depth": [3, 6, None], "min_samples_leaf": [1, 4, 8]}
forest = RandomForestClassifier(n_estimators=40, random_state=42)
searches = [GridSearchCV(forest, params, cv=cv, scoring="f1"),
            RandomizedSearchCV(forest, params, n_iter=4, cv=cv, scoring="f1",
                               random_state=42)]
for search in searches:
    search.fit(xt, yt)
    print(type(search).__name__, search.best_params_, round(search.best_score_, 3))
winner = max(searches, key=lambda s: s.best_score_)
print("Selected model, held-out F1:", round(f1_score(yv, winner.predict(xv)), 3))
