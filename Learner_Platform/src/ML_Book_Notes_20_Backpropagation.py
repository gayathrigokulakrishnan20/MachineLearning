import numpy as np

# One input -> one sigmoid hidden neuron -> one sigmoid output
x, y = 1.0, 1.0
w1, b1 = 0.5, 0.1
w2, b2 = 0.8, -0.2
learning_rate = 0.1

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def forward(x, w1, b1, w2, b2):
    z1 = w1 * x + b1
    a1 = sigmoid(z1)
    z2 = w2 * a1 + b2
    y_hat = sigmoid(z2)
    return z1, a1, z2, y_hat

# Forward pass and binary cross-entropy loss
z1, a1, z2, y_hat = forward(x, w1, b1, w2, b2)
loss_before = - (y * np.log(y_hat) + (1-y) * np.log(1-y_hat))

# Backpropagation: compute gradients using the chain rule
delta2 = y_hat - y                 # dL/dz2
dw2 = delta2 * a1
db2 = delta2
delta1 = delta2 * w2 * a1 * (1-a1) # dL/dz1
dw1 = delta1 * x
db1 = delta1

# Gradient descent: optimiser applies the parameter updates
w1 -= learning_rate * dw1
b1 -= learning_rate * db1
w2 -= learning_rate * dw2
b2 -= learning_rate * db2

_, _, _, updated_prediction = forward(x, w1, b1, w2, b2)
loss_after = - (y * np.log(updated_prediction) +
                (1-y) * np.log(1-updated_prediction))

print(f"Prediction before: {y_hat:.4f}")
print(f"Loss before:       {loss_before:.4f}")
print(f"Gradients: dw1={dw1:.4f}, dw2={dw2:.4f}")
print(f"Prediction after:  {updated_prediction:.4f}")
print(f"Loss after:        {loss_after:.4f}")
