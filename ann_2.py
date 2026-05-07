# Practical: AND-NOT Function using McCulloch-Pitts Neural Network

# McCulloch-Pitts Neuron for AND-NOT function

# Function definition
def and_not(x1, x2):
    
    # Weights
    w1 = 1      # weight for x1
    w2 = -1     # inhibitory weight for x2
    
    # Threshold
    theta = 1
    
    # Net input
    net = (x1 * w1) + (x2 * w2)
    
    # Activation function
    if net >= theta:
        return 1
    else:
        return 0

# Input combinations
inputs = [(0,0), (0,1), (1,0), (1,1)]

# Display output
print("x1  x2  Output")

for x1, x2 in inputs:
    output = and_not(x1, x2)
    print(x1, " ", x2, "   ", output)