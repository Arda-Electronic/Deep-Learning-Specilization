import matplotlib.pyplot as plt
import numpy as np

"""
shallow_nn.py: This script implements a Shallow Neural Network (1 hidden layer) from scratch using NumPy.
utils.py: This script contains utility functions for loading and preprocessing the Kaggle Breast Cancer dataset.
"""
from shallow_nn import ShallowNeuralNetwork
from utils import load_kaggle_cancer_dataset

# 1. Load Preprocessed Kaggle Dataset
X_train, Y_train, X_test, Y_test = load_kaggle_cancer_dataset(test_size=0.2, random_state=42)

print(f"X_train shape: {X_train.shape} | Y_train shape: {Y_train.shape}")
print(f"X_test shape:  {X_test.shape}  | Y_test shape:  {Y_test.shape}")

# 2. Train Shallow Neural Network (Input: 30 features, Hidden: 3 neurons, Output: 1)
model = ShallowNeuralNetwork(
    n_h=3, learning_rate=0.30, num_iterations=2000, random_state=42
)
model.fit(X_train, Y_train, print_cost=True)

# 3. Evaluate Metrics
train_acc: float = model.evaluate(X_train, Y_train)
test_acc: float = model.evaluate(X_test, Y_test)

print(f"\nTraining Set Accuracy: {train_acc:.2f}%")
print(f"Test Set Accuracy:     {test_acc:.2f}%")

# 4. Learning Curve (Cost vs Iterations)
plt.figure(figsize=(8, 5))
plt.plot(model.costs, color="#1f77b4", linewidth=2)
plt.xlabel("Iterations (x1000)")
plt.ylabel("Cost (Binary Cross-Entropy)")
plt.title(f"Loss Convergence on Kaggle Breast Cancer Dataset (Test Acc: {test_acc:.1f}%)")
plt.grid(True, linestyle="--", alpha=0.5)
plt.show()