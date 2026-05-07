# CNN Implementation using TensorFlow

# CNN (Convolutional Neural Network)
# is used for image processing,
# image classification and object detection.

# Import TensorFlow
import tensorflow as tf

# Create CNN model
model = tf.keras.Sequential()

# ------------------------------------------------
# Convolution Layer
# ------------------------------------------------
# 32 filters of size 3x3 are used
# ReLU activation function is used
# Input image size = 64x64 with RGB channels

model.add(tf.keras.layers.Conv2D(
    32,
    (3,3),
    activation='relu',
    input_shape=(64,64,3)
))

# ------------------------------------------------
# Pooling Layer
# ------------------------------------------------
# MaxPooling reduces image size
# and reduces computation

model.add(tf.keras.layers.MaxPooling2D(
    pool_size=(2,2)
))

# ------------------------------------------------
# Flatten Layer
# ------------------------------------------------
# Converts 2D data into 1D vector

model.add(tf.keras.layers.Flatten())

# ------------------------------------------------
# Fully Connected Layer
# ------------------------------------------------
# Dense layer learns important features

model.add(tf.keras.layers.Dense(
    128,
    activation='relu'
))

# ------------------------------------------------
# Output Layer
# ------------------------------------------------
# Sigmoid activation is used
# for binary classification

model.add(tf.keras.layers.Dense(
    1,
    activation='sigmoid'
))

# ------------------------------------------------
# Compile Model
# ------------------------------------------------
# Adam = optimization algorithm
# Binary crossentropy = loss function
# Accuracy = evaluation metric

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# Display model structure
model.summary()