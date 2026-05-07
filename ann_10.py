# Hopfield Network to Store 4 Vectors

import numpy as np

# Input vectors
x1 = np.array([1, -1, 1, -1])
x2 = np.array([-1, 1, -1, 1])
x3 = np.array([1, 1, -1, -1])
x4 = np.array([-1, -1, 1, 1])

# Weight calculation
W1 = np.outer(x1, x1)
W2 = np.outer(x2, x2)
W3 = np.outer(x3, x3)
W4 = np.outer(x4, x4)

# Total weight matrix
W = W1 + W2 + W3 + W4

# Remove diagonal elements
np.fill_diagonal(W, 0)

print("Weight Matrix:\n")
print(W)

# Test vector
test = np.array([1, -1, 1, -1])

# Recall process
result = np.dot(W, test)

# Activation function
output = np.where(result >= 0, 1, -1)

print("\nStored Pattern:\n")
print(output)

# Hopfield Network
#
# A Hopfield Network is a type of recurrent neural network
# used for storing and recalling patterns.
#
# It works like associative memory.
# The network remembers stored vectors and reproduces
# them when similar input is given.
#
# In Hopfield Network:
# 1. All neurons are connected to each other.
# 2. Connections are symmetric.
# 3. A neuron does not connect to itself.
#
# The weight matrix is calculated using:
#
#        W = x^T * x
#
# where:
# x = input vector
# W = weight matrix
#
# Hopfield Network uses bipolar values:
# 1  -> ON state
# -1 -> OFF state
#
# Applications:
# - Pattern recognition
# - Image restoration
# - Associative memory
# - Error correction