import numpy as np

# Input vectors (X)
X1 = np.array([1, -1, 1])
X2 = np.array([-1, 1, -1])

# Output vectors (Y)
Y1 = np.array([1, -1])
Y2 = np.array([-1, 1])

# Weight matrix calculation
W1 = np.outer(X1, Y1)
W2 = np.outer(X2, Y2)

# Total weight matrix
W = W1 + W2

print("=" * 60)
print("BIDIRECTIONAL ASSOCIATIVE MEMORY (BAM)")
print("=" * 60)
print("\nWeight Matrix:")
print(W)

# Test Pattern
X_test = np.array([1, -1, 1])

print("\n" + "=" * 60)
print("FORWARD RECALL (X → Y)")
print("=" * 60)
print("\nInput Vector (X):")
print(X_test)

# Forward recall with iteration (X → Y)
X_current = X_test.copy()
Y_current = np.zeros(2)

max_iterations = 10
for iteration in range(max_iterations):
    # Calculate output from X
    Y_net = np.dot(X_current, W)
    Y_new = np.where(Y_net >= 0, 1, -1)
    
    # Calculate output from Y (backward)
    X_net = np.dot(Y_new, W.T)
    X_new = np.where(X_net >= 0, 1, -1)
    
    print(f"\nIteration {iteration + 1}:")
    print(f"  Y output: {Y_new}")
    print(f"  X output: {X_new}")
    
    # Check for convergence
    if np.array_equal(Y_new, Y_current) and np.array_equal(X_new, X_current):
        print(f"\n✓ Converged at iteration {iteration + 1}")
        break
    
    X_current = X_new
    Y_current = Y_new

print("\n" + "=" * 60)
print("FINAL RESULTS")
print("=" * 60)
print(f"\nInput Vector (X): {X_test}")
print(f"Associated Output (Y): {Y_current}")
print(f"Recovered Input (X): {X_current}")

# Verify if it matches training data
print("\n" + "=" * 60)
print("VERIFICATION")
print("=" * 60)

if np.array_equal(X_current, X1):
    print("✓ Matches Training Pair 1: X1 → Y1")
elif np.array_equal(X_current, X2):
    print("✓ Matches Training Pair 2: X2 → Y2")
else:
    print("✗ Does not match any training pair")

# Test with noisy input
print("\n" + "=" * 60)
print("TEST WITH NOISY INPUT")
print("=" * 60)

X_noisy = np.array([1, -1, -1])  # One bit flipped
print(f"\nNoisy Input Vector: {X_noisy}")

X_current = X_noisy.copy()
Y_current = np.zeros(2)

for iteration in range(max_iterations):
    Y_net = np.dot(X_current, W)
    Y_new = np.where(Y_net >= 0, 1, -1)
    
    X_net = np.dot(Y_new, W.T)
    X_new = np.where(X_net >= 0, 1, -1)
    
    if np.array_equal(Y_new, Y_current) and np.array_equal(X_new, X_current):
        print(f"✓ Converged at iteration {iteration + 1}")
        break
    
    X_current = X_new
    Y_current = Y_new

print(f"Recovered Output (Y): {Y_current}")
print(f"Recovered Input (X): {X_current}")

if np.array_equal(X_current, X1):
    print("✓ Successfully recovered Training Pair 1!")
elif np.array_equal(X_current, X2):
    print("✓ Successfully recovered Training Pair 2!")