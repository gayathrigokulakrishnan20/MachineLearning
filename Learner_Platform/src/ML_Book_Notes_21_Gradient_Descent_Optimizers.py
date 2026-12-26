import numpy as np

# Synthetic linear-regression data: y ≈ 2.5x - 0.7
rng = np.random.default_rng(7)
X = np.linspace(-2, 2, 80)
y = 2.5 * X - 0.7 + 0.25 * rng.normal(size=80)

def loss(w, b):
    return np.mean((w * X + b - y) ** 2)

def gradients(w, b, xb, yb):
    error = w * xb + b - yb
    dw = 2 * np.mean(error * xb)
    db = 2 * np.mean(error)
    return dw, db

# Batch Gradient Descent: one update using the full dataset
w, b = 0.0, 0.0
learning_rate = 0.05
for epoch in range(100):
    dw, db = gradients(w, b, X, y)
    w -= learning_rate * dw
    b -= learning_rate * db

print("Batch GD")
print(f"  w={w:.3f}, b={b:.3f}, MSE={loss(w, b):.4f}")

# Mini-batch Gradient Descent: update using small batches
w, b = 0.0, 0.0
batch_size = 16
for epoch in range(100):
    order = rng.permutation(len(X))
    for start in range(0, len(X), batch_size):
        ids = order[start:start + batch_size]
        dw, db = gradients(w, b, X[ids], y[ids])
        w -= learning_rate * dw
        b -= learning_rate * db

print("Mini-batch GD")
print(f"  w={w:.3f}, b={b:.3f}, MSE={loss(w, b):.4f}")

# Adam: adaptive estimates of first and second gradient moments
w, b = 0.0, 0.0
m_w = m_b = v_w = v_b = 0.0
beta1, beta2, eps = 0.9, 0.999, 1e-8
lr = 0.01
step = 0
for epoch in range(100):
    order = rng.permutation(len(X))
    for start in range(0, len(X), batch_size):
        ids = order[start:start + batch_size]
        dw, db = gradients(w, b, X[ids], y[ids])
        step += 1
        m_w = beta1 * m_w + (1-beta1) * dw
        m_b = beta1 * m_b + (1-beta1) * db
        v_w = beta2 * v_w + (1-beta2) * dw**2
        v_b = beta2 * v_b + (1-beta2) * db**2

        m_w_hat = m_w / (1-beta1**step)
        m_b_hat = m_b / (1-beta1**step)
        v_w_hat = v_w / (1-beta2**step)
        v_b_hat = v_b / (1-beta2**step)

        w -= lr * m_w_hat / (np.sqrt(v_w_hat) + eps)
        b -= lr * m_b_hat / (np.sqrt(v_b_hat) + eps)

print("Adam")
print(f"  w={w:.3f}, b={b:.3f}, MSE={loss(w, b):.4f}")

# The target parameters are approximately w=2.5 and b=-0.7.
# Results can vary slightly with the random sample and optimiser settings.
