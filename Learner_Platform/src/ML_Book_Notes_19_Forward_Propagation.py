import numpy as np

# ML Book Notes #19
# Neural Networks: Forward Propagation
#
# Illustrative example:
# 3 input features -> 2 ReLU hidden neurons -> 1 sigmoid output
# The weights are fixed example values, not trained model parameters.

# 1. Input features
x = np.array([0.6, 0.2, 0.8])

# 2. Input-to-hidden weights and biases
W1 = np.array([
    [0.5, -0.4, 0.25],
    [0.2,  0.3, 0.10]
])
b1 = np.array([0.12, 0.16])

# 3. Hidden layer: weighted sum followed by ReLU
z1 = W1 @ x + b1
a1 = np.maximum(0, z1)

# 4. Hidden-to-output weights and bias
W2 = np.array([0.7, 0.8])
b2 = 0.1

# 5. Output layer: weighted sum followed by sigmoid
z2 = W2 @ a1 + b2
y_hat = 1 / (1 + np.exp(-z2))

# 6. Illustrative binary cross-entropy loss, assuming actual label y = 1
y = 1
epsilon = 1e-12  # avoids log(0) in more general examples
loss = -(y * np.log(y_hat + epsilon)
         + (1 - y) * np.log(1 - y_hat + epsilon))

print("Hidden pre-activations:", z1)
print("Hidden outputs (ReLU):", a1)
print("Output pre-activation:", z2)
print("Prediction (sigmoid):", y_hat)
print("Actual label:", y)
print("Binary cross-entropy loss:", loss)
