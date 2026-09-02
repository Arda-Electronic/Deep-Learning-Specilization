# Course 1 - Week 3: Shallow Neural Network with One Hidden Layer

A vectorized implementation of a two-layer shallow neural network built from scratch using NumPy, benchmarked on the Breast Cancer Wisconsin Diagnostic dataset for binary classification.

---

## Architecture Overview

The network consists of an input layer, one hidden layer with hyperbolic tangent ($\tanh$) activation, and a single-neuron output layer with sigmoid ($\sigma$) activation:

* **Input Layer ($L_0$):** $n_x = 30$ features (standardized diagnostic measurements)
* **Hidden Layer ($L_1$):** $n_h = 3$ hidden units with $\tanh$ non-linearity
* **Output Layer ($L_2$):** $n_y = 1$ binary prediction unit ($\hat{y} \in [0, 1]$) with Sigmoid activation

---

## Mathematical Foundations (Vectorized Formulation)

Given an input matrix $X \in \mathbb{R}^{n_x \times m}$ containing $m$ training examples:

### 1. Forward Propagation

$$Z^{[1]} = W^{[1]} X + b^{[1]}$$

$$A^{[1]} = \tanh(Z^{[1]})$$

$$Z^{[2]} = W^{[2]} A^{[1]} + b^{[2]}$$

$$A^{[2]} = \sigma(Z^{[2]}) = \frac{1}{1 + e^{-Z^{[2]}}}$$

### 2. Binary Cross-Entropy Cost

$$J(W^{[1]}, b^{[1]}, W^{[2]}, b^{[2]}) = -\frac{1}{m} \sum_{i=1}^{m} \Big( y^{(i)} \log(a^{[2](i)}) + (1 - y^{(i)}) \log(1 - a^{[2](i)}) \Big)$$

### 3. Backward Propagation

Gradients are computed across all $m$ examples simultaneously using matrix calculus:

$$dZ^{[2]} = A^{[2]} - Y$$

$$dW^{[2]} = \frac{1}{m} dZ^{[2]} (A^{[1]})^T$$

$$db^{[2]} = \frac{1}{m} \sum_{i=1}^{m} dZ^{[2](i)}$$

$$dZ^{[1]} = (W^{[2]})^T dZ^{[2]} \odot (1 - (A^{[1]})^2)$$

$$dW^{[1]} = \frac{1}{m} dZ^{[1]} X^T$$

$$db^{[1]} = \frac{1}{m} \sum_{i=1}^{m} dZ^{[1](i)}$$

> *Note: $\odot$ denotes element-wise (Hadamard) product, exploiting the derivative identity $\frac{d}{dz}\tanh(z) = 1 - \tanh^2(z)$.*

### 4. Gradient Descent Parameter Update

For each layer $l \in \{1, 2\}$ with learning rate $\alpha$:

$$W^{[l]} = W^{[l]} - \alpha \cdot dW^{[l]}$$

$$b^{[l]} = b^{[l]} - \alpha \cdot db^{[l]}$$

---

## Repository Structure

```text
c1w3_shallow/
├── __init__.py              # Package initialization
├── shallow_nn.py            # Core ShallowNeuralNetwork class (OOP implementation)
├── utils.py                 # Dataset loader, scaler, and synthetic data helpers
└── cancer_benchmark.py      # Standalone benchmark and loss convergence plotting script
```

### Console Output & Results
```text
Dataset Loaded Successfully:
 -> X_train: (30, 455) | Y_train: (1, 455)
 -> X_test:  (30, 114)  | Y_test:  (1, 114)

Cost after iteration 1: 0.6929973711360634
Cost after iteration 500: 0.034258848629954305
Cost after iteration 1000: 0.025352646725291174
Cost after iteration 1500: 0.020852584998825044
Cost after iteration 2000: 0.017667189651887173
```
| Metric | Value |
| :--- | :--- |
| Input Features (n_x) | 30 |
| Hidden Units (n_h) | 3 |
| Learning Rate (alpha) | 0.3 |
| Iterations | 2000 |
| Final Cost | 0.017667 |
| Training Accuracy | %99.34 |
| Test Accuracy | %97.37 |
---