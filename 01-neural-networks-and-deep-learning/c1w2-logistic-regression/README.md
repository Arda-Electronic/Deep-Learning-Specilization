# Course 1 Week 2: Logistic Regression with a Neural Network Mindset

This module implements a fully vectorized **Binary Logistic Regression Classifier** built entirely from scratch using pure **NumPy**. The algorithm is framed and structured with a single-layer neural network mindset, eliminating explicit loops across training examples.

---

## 📐 Mathematical Formulation & Vectorization

Given a dataset of $m$ training examples with $n_x$ features:
* **Feature Matrix:** $X \in \mathbb{R}^{n_x \times m}$
* **Ground Truth Labels:** $Y \in \mathbb{R}^{1 \times m} \quad (y^{(i)} \in \{0, 1\})$
* **Weights & Bias:** $w \in \mathbb{R}^{n_x \times 1}, \quad b \in \mathbb{R}$

### 1. Forward Propagation
* **Linear Combination:**
  $$Z = w^T X + b \in \mathbb{R}^{1 \times m}$$
* **Activation (Sigmoid):**
  $$A = \sigma(Z) = \frac{1}{1 + e^{-Z}} \in \mathbb{R}^{1 \times m}$$
* **Binary Cross-Entropy Cost Function:**
  $$J(w, b) = -\frac{1}{m} \sum_{i=1}^{m} \left[ y^{(i)} \log(a^{(i)}) + (1 - y^{(i)}) \log(1 - a^{(i)}) \right]$$

### 2. Backward Propagation (Vectorized Gradients)
Applying the chain rule:
* **Activation Derivative:**
  $$dZ = \frac{\partial J}{\partial Z} = A - Y \in \mathbb{R}^{1 \times m}$$
* **Weight Gradients:**
  $$dw = \frac{\partial J}{\partial w} = \frac{1}{m} X \cdot dZ^T \in \mathbb{R}^{n_x \times 1}$$
* **Bias Gradient:**
  $$db = \frac{\partial J}{\partial b} = \frac{1}{m} \sum_{i=1}^{m} dZ^{(i)} \in \mathbb{R}$$

### 3. Parameter Update (Batch Gradient Descent)
$$w := w - \alpha \cdot dw$$
$$b := b - \alpha \cdot db$$
*(where $\alpha$ is the learning rate)*

---

## 📁 Module Architecture

```text
c1w2-logistic-regression/
│
├── logistic_regression.py   # Standalone NumPy LogisticRegressionScratch class
├── demo.py                  # End-to-end training pipeline & evaluation
├── learning_curve.png       # Saved cost convergence plot
└── README.md                # Mathematical derivations and documentation
```

---

## 🧪 Benchmark & Experimental Setup

Instead of synthetic data, the model is evaluated on the **Scikit-Learn Breast Cancer Wisconsin Diagnostic Dataset**:
* **Samples ($m$):** 569 instances (80% Train, 20% Test)
* **Features ($n_x$):** 30 continuous cell nuclei features
* **Preprocessing:** Feature standardization ($z = \frac{x - \mu}{\sigma}$) via `StandardScaler`
* **Matrix Transposition:** Formatted to Course 1 convention: $(n_x, m)$

---

## 🚀 Execution & Usage

Ensure dependencies are installed, then execute the benchmark script:

```bash
# Navigate to the module directory
cd 01-neural-networks-and-deep-learning/c1w2-logistic-regression

# Run the training and evaluation pipeline
python demo.py
```

---

## 📊 Results & Convergence

| Metric | Score |
| :--- | :---: |
| **Train Accuracy** | **~98.90%** |
| **Test Accuracy** | **~97.37%** |
| **Optimization Method** | Batch Gradient Descent |
| **Hyperparameters** | $\alpha = 0.05, \text{ iterations} = 2000$ |

### Cost Function Convergence
The binary cross-entropy loss monotonically decreases over 2,000 iterations, demonstrating stable numerical gradient descent:

![Learning Curve](learning_curve.png)