"""
Complete Model Comparison: Shallow Neural Network vs. Deep Neural Network
Course 1 (Week 3 vs. Week 4) Benchmark on the Breast Cancer Dataset.
"""

import os
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

# -------------------------------------------------------------------------
# 1. Dynamic Path Configuration (Prevents ModuleNotFoundError)
# -------------------------------------------------------------------------
# Resolve script directory and parent repository root
CURRENT_DIR = Path(__file__).resolve().parent
PARENT_DIR = CURRENT_DIR.parent

# Ensure both paths are in sys.path with priority
for path in [str(CURRENT_DIR), str(PARENT_DIR)]:
    if path not in sys.path:
        sys.path.insert(0, path)

# -------------------------------------------------------------------------
# 2. Package Imports
# -------------------------------------------------------------------------
try:
    from c1w4_deep_nn import DeepNeuralNetwork
    from c1w3_shallow_nn.shallow_nn import ShallowNeuralNetwork
    from c1w3_shallow_nn.utils import load_kaggle_cancer_dataset
except ModuleNotFoundError as e:
    raise ModuleNotFoundError(
        f"Failed to import project packages: {e}. "
        "Ensure running from the repository root or that package folders contain __init__.py."
    )

# -------------------------------------------------------------------------
# 3. Dataset Loading & Preprocessing
# -------------------------------------------------------------------------
# Load standardized Breast Cancer dataset with fixed random state for reproducibility
X_train, Y_train, X_test, Y_test = load_kaggle_cancer_dataset(
    test_size=0.2, random_state=42
)
n_features = X_train.shape[0]  # Number of input features (30 for Breast Cancer)

print(f"Dataset Loaded Successfully:")
print(f" -> Training samples: {X_train.shape[1]}")
print(f" -> Test samples:     {X_test.shape[1]}")
print(f" -> Feature dimension:{n_features}\n")

# -------------------------------------------------------------------------
# 4. Model Training
# -------------------------------------------------------------------------
NUM_ITERATIONS = 2000

# Week 3 Model: Shallow Neural Network (Architecture: [30 -> 3 -> 1], tanh -> sigmoid)
print("Training Shallow Neural Network (Week 3)...")
shallow_model = ShallowNeuralNetwork(
    n_h=3,
    learning_rate=0.3,
    num_iterations=NUM_ITERATIONS,
    random_state=42,
)
shallow_model.fit(X_train, Y_train, print_cost=True)

print()
# Week 4 Model: Deep Neural Network (Architecture: [30 -> 16 -> 8 -> 4 -> 1], ReLU -> sigmoid)
print("Training Deep Neural Network (Week 4)...")
deep_model = DeepNeuralNetwork(
    layer_dims=[n_features, 16, 8, 4, 1],
    learning_rate=0.05,
    num_iterations=NUM_ITERATIONS,
    random_state=42,
)
deep_model.fit(X_train, Y_train, print_cost=True)

# -------------------------------------------------------------------------
# 5. Performance Evaluation & Benchmarking
# -------------------------------------------------------------------------
shallow_train_acc = shallow_model.evaluate(X_train, Y_train)
shallow_test_acc = shallow_model.evaluate(X_test, Y_test)

deep_train_acc = deep_model.evaluate(X_train, Y_train)
deep_test_acc = deep_model.evaluate(X_test, Y_test)

print("\n" + "=" * 68)
print(f"{'Model Architecture':<32} | {'Train Acc (%)':<15} | {'Test Acc (%)':<15}")
print("=" * 68)
print(
    f"{'Week 3: Shallow NN [30, 3, 1]':<32} | {shallow_train_acc:<15.2f} | {shallow_test_acc:<15.2f}"
)
print(
    f"{'Week 4: Deep NN [30, 16, 8, 4, 1]':<32} | {deep_train_acc:<15.2f} | {deep_test_acc:<15.2f}"
)
print("=" * 68 + "\n")

# -------------------------------------------------------------------------
# 6. Cost Convergence Visualization (Shape-Safe)
# -------------------------------------------------------------------------
# Dynamically match X-axis iterations with recorded cost lengths to avoid shape mismatch
x_shallow = np.linspace(0, NUM_ITERATIONS, len(shallow_model.costs))
x_deep = np.linspace(0, NUM_ITERATIONS, len(deep_model.costs))

plt.figure(figsize=(10, 5.5))
plt.plot(
    x_shallow,
    shallow_model.costs,
    label=f"Week 3: Shallow NN (lr=0.3, Test Acc: {shallow_test_acc:.2f}%)",
    color="#d95f02",
    linewidth=2,
    marker="o",
    markersize=5,
)
plt.plot(
    x_deep,
    deep_model.costs,
    label=f"Week 4: Deep NN (lr=0.05, Test Acc: {deep_test_acc:.2f}%)",
    color="#1b9e77",
    linewidth=2,
)

plt.title("Convergence Comparison: Shallow NN vs. Deep L-Layer NN", fontsize=13)
plt.xlabel("Iterations", fontsize=11)
plt.ylabel("Binary Cross-Entropy Cost", fontsize=11)
plt.grid(True, linestyle="--", alpha=0.6)
plt.legend(fontsize=10)
plt.tight_layout()
plt.show()