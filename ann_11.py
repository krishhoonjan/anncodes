# CNN Object Detection using TensorFlow

# CNN is used for image classification
# and object detection.

import tensorflow as tf

# Create CNN Model
model = tf.keras.Sequential()

# ------------------------------------------------
# Convolution Layer
# ------------------------------------------------

model.add(tf.keras.layers.Conv2D(
    32,
    (3,3),
    activation='relu',
    input_shape=(64,64,3)
))

# ------------------------------------------------
# Pooling Layer
# ------------------------------------------------

model.add(tf.keras.layers.MaxPooling2D(
    pool_size=(2,2)
))

# ------------------------------------------------
# Flatten Layer
# ------------------------------------------------

model.add(tf.keras.layers.Flatten())

# ------------------------------------------------
# Fully Connected Layer
# ------------------------------------------------

model.add(tf.keras.layers.Dense(
    128,
    activation='relu'
))

# ------------------------------------------------
# Output Layer
# ------------------------------------------------

model.add(tf.keras.layers.Dense(
    1,
    activation='sigmoid'
))

# ------------------------------------------------
# Compile Model with Evaluation Metrics
# ------------------------------------------------

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=[
        'accuracy',
        tf.keras.metrics.Precision(),
        tf.keras.metrics.Recall()
    ]
)

# Display Model Summary
model.summary()

# ------------------------------------------------
# Example Performance Metrics
# ------------------------------------------------

TP = 50
TN = 40
FP = 5
FN = 5

# Accuracy
accuracy = (TP + TN) / (TP + TN + FP + FN)

# Precision
precision = TP / (TP + FP)

# Recall
recall = TP / (TP + FN)

# F1 Score
f1 = 2 * precision * recall / (precision + recall)

# IoU
iou = TP / (TP + FP + FN)

# Display Metrics
print("\nAccuracy:", accuracy)

print("Precision:", precision)

print("Recall:", recall)

print("F1 Score:", f1)

print("IoU:", iou)