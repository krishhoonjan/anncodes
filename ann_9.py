import numpy as np

# Data
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
Y = np.array([[0], [1], [1], [0]])

# Initialize
np.random.seed(42)
W1, B1 = np.random.randn(2, 2) * 0.5, np.random.randn(1, 2) * 0.5
W2, B2 = np.random.randn(2, 1) * 0.5, np.random.randn(1, 1) * 0.5

sigmoid = lambda x: 1 / (1 + np.exp(-np.clip(x, -500, 500)))
sig_deriv = lambda x: x * (1 - x)

# Train
lr = 1.0
for epoch in range(5000):
    h = sigmoid(np.dot(X, W1) + B1)
    o = sigmoid(np.dot(h, W2) + B2)
    
    do = (Y - o) * sig_deriv(o)
    dh = do.dot(W2.T) * sig_deriv(h)
    
    W2 += lr * h.T.dot(do)
    B2 += lr * np.sum(do, axis=0, keepdims=True)
    W1 += lr * X.T.dot(dh)
    B1 += lr * np.sum(dh, axis=0, keepdims=True)
    
    if (epoch + 1) % 1000 == 0:
        print(f"Epoch {epoch + 1} - Loss: {np.mean((Y - o) ** 2):.6f}")

# Test
h = sigmoid(np.dot(X, W1) + B1)
o = sigmoid(np.dot(h, W2) + B2)

print("\nInput\t\tTarget\tPred\tCorrect?")
correct = sum(1 for i in range(4) if round(o[i][0]) == Y[i][0])
for i in range(4):
    print(f"{X[i]}\t\t{Y[i][0]}\t{o[i][0]:.3f}\t{'✓' if round(o[i][0]) == Y[i][0] else '✗'}")
print(f"\nAccuracy: {correct}/4")