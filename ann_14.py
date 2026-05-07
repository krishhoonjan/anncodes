# MNIST Handwritten Digit Detection using TensorFlow

# MNIST dataset contains handwritten digits from 0 to 9

import tensorflow as tf

# Load MNIST Dataset
(X_train, Y_train), (X_test, Y_test) = \
tf.keras.datasets.mnist.load_data()

# Normalize data
X_train = X_train / 255.0
X_test = X_test / 255.0

# Create Neural Network Model
model = tf.keras.Sequential()

# Flatten Layer
# Converts 28x28 image into 1D vector

model.add(tf.keras.layers.Flatten(
    input_shape=(28,28)
))

# Hidden Layer
model.add(tf.keras.layers.Dense(
    128,
    activation='relu'
))

# Output Layer
# 10 neurons for digits 0 to 9

model.add(tf.keras.layers.Dense(
    10,
    activation='softmax'
))

# Compile Model
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Train Model
model.fit(X_train, Y_train, epochs=5)

# Evaluate Model
loss, accuracy = model.evaluate(X_test, Y_test)

print("\nAccuracy:", accuracy)