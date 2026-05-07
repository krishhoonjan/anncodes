# Practical: Plot Activation Functions in Neural Networks

import numpy as np
import matplotlib.pyplot as plt

# Generate x values
x = np.linspace(-10, 10, 200)

# Activation Functions
linear = x

sigmoid = 1 / (1 + np.exp(-x))

tanh = np.tanh(x)

relu = np.maximum(0, x)

# Create plots
plt.figure(figsize=(10, 8))

# Linear Function
plt.subplot(2, 2, 1)
plt.plot(x, linear)
plt.title("Linear Function")
plt.grid(True)

# Sigmoid Function
plt.subplot(2, 2, 2)
plt.plot(x, sigmoid)
plt.title("Sigmoid Function")
plt.grid(True)

# Tanh Function
plt.subplot(2, 2, 3)
plt.plot(x, tanh)
plt.title("Tanh Function")
plt.grid(True)

# ReLU Function
plt.subplot(2, 2, 4)
plt.plot(x, relu)
plt.title("ReLU Function")
plt.grid(True)

# Adjust layout
plt.tight_layout()

# Show plots
plt.show()