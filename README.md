# Handwritten Digit Recognition (MNIST)

## 📌 Overview

This project implements a complete machine learning pipeline for handwritten digit classification using the MNIST dataset.
Two neural network models were developed and compared: a simple fully connected neural network and a deeper Convolutional Neural Network (CNN).

The goal is to evaluate model performance, analyze errors, and understand how model complexity impacts accuracy.

---

## 📊 Dataset

- Dataset: MNIST
- 60,000 training images / 10,000 test images
- Image size: 28x28 pixels (grayscale)
- Classes: digits from 0 to 9

---

## ⚙️ Data Preprocessing

- Reshaped images to (28, 28, 1)
- Normalized pixel values to range [0,1]
- Applied one-hot encoding to labels

---

## 🤖 Models

### 1. Simple Neural Network

- Flatten layer
- Dense (128 neurons, ReLU)
- Output layer (10 neurons, Softmax)

👉 Used as a baseline model.

---

### 2. Convolutional Neural Network (CNN)

- Conv2D (32 filters) + MaxPooling
- Conv2D (64 filters) + MaxPooling
- Flatten
- Dense (128 neurons, ReLU)
- Output layer (Softmax)

👉 Captures spatial features in images.

---

## 📈 Training

- Optimizer: Adam
- Loss function: Categorical Crossentropy
- Batch size: 128
- Epochs:
  - Simple model: 10
  - CNN: 5

---

## 📊 Results

| Model     | Accuracy |
| --------- | -------- |
| Simple NN | ~97%     |
| CNN       | ~98-99%  |

👉 The CNN model outperforms the simple neural network.

---

## 🔍 Evaluation

### Confusion Matrix

- Most predictions lie on the diagonal (correct classifications)
- Errors occur between visually similar digits:
  - 3 ↔ 5
  - 4 ↔ 9
  - 2 ↔ 7

---

### Error Analysis

Misclassified images were visualized to better understand model weaknesses.

👉 Findings:

- Errors happen when digits have similar shapes
- Some handwritten samples are ambiguous even for humans

---

## ⚡ Hyperparameters Discussion

- Increasing epochs improved accuracy but increased training time
- Batch size affected training stability
- CNN architecture significantly improved performance due to spatial feature extraction

---

## 🏁 Conclusion

- The CNN model achieved higher accuracy and better generalization
- Error analysis showed that most mistakes are due to visual similarity between digits
- Deep learning models are more effective for image classification tasks compared to simple neural networks

---

## 🚀 Future Improvements

- Try dropout (regularization)
- Tune learning rate
- Use deeper CNN architectures
- Apply data augmentation

---

## ▶️ How to Run

```bash
python train_digit_recognizer.py
```

---

## 🧠 Key Takeaway

This project demonstrates how model complexity and proper evaluation techniques (confusion matrix and error analysis) improve understanding and performance in classification tasks.
