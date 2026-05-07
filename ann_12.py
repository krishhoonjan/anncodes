# Logistic Regression using TensorFlow

import tensorflow as tf
import numpy as np

# Input Data
X = np.array([[0],
              [1],
              [2],
              [3]], dtype=float)

# Output Data
Y = np.array([[0],
              [0],
              [1],
              [1]], dtype=float)

# Create Model
model = tf.keras.Sequential([
    tf.keras.layers.Dense(1,
                          activation='sigmoid',
                          input_shape=(1,))
])

# Compile Model
model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy'])

# Train Model
model.fit(X, Y, epochs=100)

# Evaluate Model
loss, accuracy = model.evaluate(X, Y)

print("\nAccuracy:", accuracy)

# Prediction
print("\nPredictions:")
print(model.predict(X))