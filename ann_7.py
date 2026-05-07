import numpy as np

# XOR Input/Output
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
Y = np.array([[0], [1], [1], [0]])

# Initialize weights and bias
np.random.seed(42)
W1 = np.random.randn(2, 2) * 0.5
B1 = np.random.randn(1, 2) * 0.5
W2 = np.random.randn(2, 1) * 0.5
B2 = np.random.randn(1, 1) * 0.5

# Activation functions
sigmoid = lambda x: 1 / (1 + np.exp(-np.clip(x, -500, 500)))
sigmoid_derivative = lambda x: x * (1 - x)

# Training
learning_rate = 0.5
for epoch in range(5000):
    # Forward propagation
    hidden_output = sigmoid(np.dot(X, W1) + B1)
    final_output = sigmoid(np.dot(hidden_output, W2) + B2)
    
    # Backpropagation
    d_output = (Y - final_output) * sigmoid_derivative(final_output)
    d_hidden = d_output.dot(W2.T) * sigmoid_derivative(hidden_output)
    
    # Update weights and biases
    W2 += learning_rate * hidden_output.T.dot(d_output)
    B2 += learning_rate * np.sum(d_output, axis=0, keepdims=True)
    W1 += learning_rate * X.T.dot(d_hidden)
    B1 += learning_rate * np.sum(d_hidden, axis=0, keepdims=True)
    
    if (epoch + 1) % 1000 == 0:
        loss = np.mean((Y - final_output) ** 2)
        print(f"Epoch {epoch + 1} - Loss: {loss:.6f}")

# Test
hidden_output = sigmoid(np.dot(X, W1) + B1)
final_output = sigmoid(np.dot(hidden_output, W2) + B2)

print("\nInput\t\tTarget\tPrediction\tCorrect?")
correct = sum(1 for i in range(4) if round(final_output[i][0]) == Y[i][0])
for i in range(4):
    pred = round(final_output[i][0])
    print(f"{X[i]}\t\t{Y[i][0]}\t{final_output[i][0]:.4f}\t\t{'✓' if pred == Y[i][0] else '✗'}")

print(f"\nAccuracy: {correct}/4 ({correct*25}%)")