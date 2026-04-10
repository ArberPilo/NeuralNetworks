import keras
from keras.datasets import mnist
from keras.models import Sequential
from keras.layers import Dense, Conv2D, MaxPooling2D, Flatten
from keras.utils import to_categorical
from sklearn.metrics import confusion_matrix
import numpy as np

# Load the data
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# Preprocess
x_train = x_train.reshape(x_train.shape[0], 28, 28, 1).astype("float32") / 255
x_test = x_test.reshape(x_test.shape[0], 28, 28, 1).astype("float32") / 255

# One-hot encoding
y_train = to_categorical(y_train, 10)
y_test = to_categorical(y_test, 10)

# =========================
# SIMPLE MODEL
# =========================
simple_model = Sequential()
simple_model.add(Flatten(input_shape=(28, 28, 1)))
simple_model.add(Dense(128, activation="relu"))
simple_model.add(Dense(10, activation="softmax"))

simple_model.compile(
    loss="categorical_crossentropy",
    optimizer="adam",
    metrics=["accuracy"]
)

simple_model.fit(
    x_train, y_train,
    batch_size=128,
    epochs=10,
    validation_data=(x_test, y_test),
    verbose=1   # 👉 kjo siguron green bars
)

simple_score = simple_model.evaluate(x_test, y_test, verbose=0)
print(f"\nSimple Model Accuracy: {simple_score[1]:.4f}")

# =========================
# CNN MODEL (DEEP)
# =========================
model = Sequential()
model.add(Conv2D(32, (3, 3), activation="relu", input_shape=(28, 28, 1)))
model.add(MaxPooling2D((2, 2)))
model.add(Conv2D(64, (3, 3), activation="relu"))
model.add(MaxPooling2D((2, 2)))
model.add(Flatten())
model.add(Dense(128, activation="relu"))
model.add(Dense(10, activation="softmax"))

model.compile(
    loss="categorical_crossentropy",
    optimizer="adam",
    metrics=["accuracy"]
)

model.fit(
    x_train, y_train,
    batch_size=128,
    epochs=5,
    validation_data=(x_test, y_test),
    verbose=1   # 👉 green bars
)

# CNN Accuracy
score = model.evaluate(x_test, y_test, verbose=0)
print(f"\nCNN Model Accuracy: {score[1]:.4f}")

# Save model
model.save("mnist.h5")

# =========================
# CONFUSION MATRIX
# =========================

print("\nCalculating Confusion Matrix...")

y_pred = model.predict(x_test, verbose=0)  # 👉 heq spam output
y_pred_classes = np.argmax(y_pred, axis=1)
y_true = np.argmax(y_test, axis=1)

cm = confusion_matrix(y_true, y_pred_classes)

print("\nConfusion Matrix:")
print(cm)

# =========================
# COMPARISON
# =========================
print("\n--- Model Comparison ---")
print(f"Simple Model Accuracy: {simple_score[1]:.4f}")
print(f"CNN Model Accuracy: {score[1]:.4f}")

if score[1] > simple_score[1]:
    print("CNN performs better")
else:
    print("Simple model performs better")
