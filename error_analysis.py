from keras.models import load_model
from keras.datasets import mnist
from keras.utils import to_categorical
import numpy as np
import matplotlib.pyplot as plt

# Load model
model = load_model("mnist.h5", compile=False)

# Load data
(_, _), (x_test, y_test) = mnist.load_data()

# Preprocess
x_test = x_test.reshape(x_test.shape[0], 28, 28, 1).astype("float32") / 255
y_test = to_categorical(y_test, 10)

# Predictions
y_pred = model.predict(x_test, verbose=0)
y_pred_classes = np.argmax(y_pred, axis=1)
y_true = np.argmax(y_test, axis=1)

# Errors
errors = np.where(y_pred_classes != y_true)[0]

print(f"Number of errors: {len(errors)}")

# Show images
plt.figure(figsize=(10,5))

for i in range(6):
    idx = errors[i]
    plt.subplot(2,3,i+1)
    plt.imshow(x_test[idx].reshape(28,28), cmap='gray')
    plt.title(f"Pred: {y_pred_classes[idx]}, True: {y_true[idx]}")
    plt.axis('off')

plt.show()