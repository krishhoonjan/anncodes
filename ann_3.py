import numpy as np

# Input ASCII values (0 to 9)
inputs = np.array([48, 49, 50, 51, 52, 53, 54, 55, 56, 57])

# Target outputs
# Even = 1
# Odd  = 0
targets = np.array([1, 0, 1, 0, 1, 0, 1, 0, 1, 0])

# Initialize weight and bias
weight = 0.5
bias = -25

# Step Activation Function
def activation(net):
    if net >= 0:
        return 1
    else:
        return 0

print("ASCII\tNumber\tActual\tPrediction\tCorrect?")
print("-" * 50)

correct = 0

# Testing Perceptron
for i in range(len(inputs)):
    x = inputs[i]
    
    # Net input calculation
    net_input = (x * weight) + bias
    
    # Output from perceptron
    perceptron_output = activation(net_input)
    
    # Convert ASCII to actual number
    number = int(chr(x))
    
    # Actual target (1 for even, 0 for odd)
    actual_target = targets[i]
    
    # Check if prediction is correct
    is_correct = "✓" if perceptron_output == actual_target else "✗"
    
    if perceptron_output == actual_target:
        correct += 1
    
    # Display result
    actual_label = "Even" if actual_target == 1 else "Odd"
    predicted_label = "Even" if perceptron_output == 1 else "Odd"
    
    print(f"{x}\t{number}\t{actual_label}\t{predicted_label}\t{is_correct}")

print("-" * 50)
print(f"Accuracy: {correct}/{len(inputs)} ({correct/len(inputs)*100:.1f}%)")