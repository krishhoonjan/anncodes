# Back Propagation Network for XOR Function

import numpy as np

# Input and Output
X = np.array([[0,0],
              [0,1],
              [1,0],
              [1,1]])

Y = np.array([[0],
              [1],
              [1],
              [0]])

# Initialize weights
W1 = np.random.rand(2,2)
W2 = np.random.rand(2,1)

# Sigmoid Function
def sigmoid(x):
    return 1/(1 + np.exp(-x))

# Derivative of Sigmoid
def derivative(x):
    return x * (1 - x)

# Training
for i in range(5000):

    # Forward Propagation
    hidden = sigmoid(np.dot(X, W1))

    output = sigmoid(np.dot(hidden, W2))

    # Error
    error = Y - output

    # Back Propagation
    d_output = error * derivative(output)

    hidden_error = d_output.dot(W2.T)

    d_hidden = hidden_error * derivative(hidden)

    # Update Weights
    W2 += hidden.T.dot(d_output)

    W1 += X.T.dot(d_hidden)

# Final Output
print("Predicted Output:\n")

print(np.round(output))