import numpy as np
import matplotlib.pyplot as plt

# Compare the activation second moment across 20 untrained ReLU layers.
# Same input and random weight directions for each strategy.
rng = np.random.default_rng(42)
width, depth = 128, 20
X = rng.normal(size=(512, width))
weights = [rng.normal(size=(width, width)) for _ in range(depth)]
scales = {"Small random": 0.01, "Xavier": 1/np.sqrt(width),
          "He": np.sqrt(2/width), "Large random": 0.2}
for name, scale in scales.items():
    a = X.copy()
    moments = [np.mean(a**2)]
    for W in weights:
        a = np.maximum(0, a @ (W * scale))
        moments.append(np.mean(a**2))
    print(name, "final second moment:", moments[-1])
    plt.semilogy(range(depth+1), moments, label=name)
plt.xlabel("Layer")
plt.ylabel("Mean squared activation")
plt.legend()
plt.tight_layout()
plt.show()
