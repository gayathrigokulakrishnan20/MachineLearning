import numpy as np
import matplotlib.pyplot as plt

# Scalar chain-rule illustration, not a trained neural network.
layers = np.arange(1, 21)
for derivative in (0.5, 1.0, 1.5):
    gradients = derivative ** layers
    print(f'Local derivative={derivative}: gradient at layer 20={gradients[-1]:.9g}')
    plt.semilogy(layers, gradients, label=f'd = {derivative}')
plt.xlabel('Number of backward steps')
plt.ylabel('Gradient magnitude (log scale)')
plt.legend()
plt.grid(alpha=.25)
plt.tight_layout()
plt.show()

# Global norm clipping example
g = np.array([30., 40.])
max_norm = 5.
clipped = g * min(1., max_norm / np.linalg.norm(g))
print('Before clipping:', g, 'norm:', np.linalg.norm(g))
print('After clipping:', clipped, 'norm:', np.linalg.norm(clipped))
