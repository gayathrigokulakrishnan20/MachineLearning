"""Companion exercise: compare training and validation errors for Ridge models."""
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

rng = np.random.default_rng(42)
x = rng.uniform(-2, 2, (100, 1))
y = x[:, 0] ** 2 + rng.normal(0, 0.45, size=len(x))
xt, xv, yt, yv = train_test_split(x, y, random_state=42)
for degree, alpha in [(1, 0.1), (2, 0.1), (16, 1e-8), (16, 0.1), (16, 100)]:
    model = make_pipeline(PolynomialFeatures(degree, include_bias=False),
                          StandardScaler(), Ridge(alpha=alpha))
    model.fit(xt, yt)
    train = np.mean((model.predict(xt) - yt)**2)
    val = np.mean((model.predict(xv) - yv)**2)
    print(f"Degree {degree:2d} | alpha {alpha:g} | train MSE {train:.4f} | validation MSE {val:.4f}")
