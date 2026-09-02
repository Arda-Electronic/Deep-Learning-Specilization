# Course 1 - Week 4: Deep L-Layer Neural Network

A fully vectorized, modular implementation of an arbitrary-depth ($L$-layer) deep neural network built from scratch using NumPy, benchmarked alongside the shallow architecture on the Breast Cancer Wisconsin Diagnostic dataset.

---

## Architecture Overview

The network implementation dynamically supports arbitrary layer configurations $[n^{[0]}, n^{[1]}, \dots, n^{[L]}]$. For the diagnostic benchmark, the architecture is configured as:

* **Input Layer ($L_0$):** $n^{[0]} = 30$ standardized numerical diagnostic features
* **Hidden Layer 1 ($L_1$):** $n^{[1]} = 16$ units with Rectified Linear Unit ($\text{ReLU}$) activation
* **Hidden Layer 2 ($L_2$):** $n^{[2]} = 8$ units with $\text{ReLU}$ activation
* **Hidden Layer 3 ($L_3$):** $n^{[3]} = 4$ units with $\text{ReLU}$ activation
* **Output Layer ($L_4$):** $n^{[4]} = 1$ binary prediction probability ($\hat{y} \in [0, 1]$) with Sigmoid activation

---

## Mathematical Foundations (Vectorized Formulation)

Given an input matrix $X \in \mathbb{R}^{n^{[0]} \times m}$ containing $m$ training samples where $A^{[0]} = X$:

### 1. Forward Propagation

For hidden layers $l \in \{1, 2, \dots, L-1\}$:

$$Z^{[l]} = W^{[l]} A^{[l-1]} + b^{[l]}$$

$$A^{[l]} = \text{ReLU}(Z^{[l]}) = \max(0, Z^{[l]})$$

For the output layer $L$:

$$Z^{[L]} = W^{[L]} A^{[L-1]} + b^{[L]}$$

$$A^{[L]} = \sigma(Z^{[L]}) = \frac{1}{1 + e^{-Z^{[L]}}}$$

Linear tuples $(A^{[l-1]}, W^{[l]}, b^{[l]})$ and pre-activations $Z^{[l]}$ are preserved in caches for gradient calculation.

### 2. Binary Cross-Entropy Cost Function

$$J(W, b) = -\frac{1}{m} \sum_{i=1}^{m} \Big( y^{(i)} \log(a^{[L](i)}) + (1 - y^{(i)}) \log(1 - a^{[L](i)}) \Big)$$

### 3. Backward Propagation

Gradients are calculated via reverse accumulation from layer $L$ to layer $1$:

* **Output Layer ($l = L$):**

  $$dZ^{[L]} = A^{[L]} - Y$$

  $$dW^{[L]} = \frac{1}{m} dZ^{[L]} (A^{[L-1]})^T$$

  $$db^{[L]} = \frac{1}{m} \sum_{i=1}^{m} dZ^{[L](i)}$$

  $$dA^{[L-1]} = (W^{[L]})^T dZ^{[L]}$$

* **Hidden Layers ($l = L-1, \dots, 1$):**

  $$dZ^{[l]} = dA^{[l]} \odot \mathbb{I}(Z^{[l]} > 0)$$

  $$dW^{[l]} = \frac{1}{m} dZ^{[l]} (A^{[l-1]})^T$$

  $$db^{[l]} = \frac{1}{m} \sum_{i=1}^{m} dZ^{[l](i)}$$

  $$dA^{[l-1]} = (W^{[l]})^T dZ^{[l]}$$

### 4. Gradient Descent Updates

$$W^{[l]} = W^{[l]} - \alpha \cdot dW^{[l]} \quad \text{for } l \in \{1, \dots, L\}$$

$$b^{[l]} = b^{[l]} - \alpha \cdot db^{[l]} \quad \text{for } l \in \{1, \dots, L\}$$

---

## Repository Structure

```text
c1w4_deepneuralnetwork/
├── __init__.py                 # Package initialization and public interface
├── activation.py               # Activation functions (ReLU, Sigmoid) and derivatives
├── forward_propagation.py      # Linear and activation forward computations with cache storage
├── backward_propagation.py     # Multi-layer backward pass and gradient derivations
├── model.py                    # DeepNeuralNetwork class (initialization, fit, predict, evaluate)
├── complete_comparision.py     # End-to-end benchmark and comparison with Week 3 Shallow NN
└── README.md                   # Documentation and technical report
```

---

### Benchmark Results & Console Output
```text
Dataset Loaded Successfully:
 -> Training samples: 455
 -> Test samples:     114
 -> Feature dimension: 30

--------------------------------------------------
[1/2] Training Shallow Neural Network (Week 3)...
--------------------------------------------------
Iteration     1 | Cost: 0.692997
Iteration   500 | Cost: 0.034259
Iteration  1000 | Cost: 0.025353
Iteration  1500 | Cost: 0.020853
Iteration  2000 | Cost: 0.017667

--------------------------------------------------
[2/2] Training Deep Neural Network (Week 4)...
--------------------------------------------------
Iteration     1 | Cost: 0.669969
Iteration   500 | Cost: 0.038483
Iteration  1000 | Cost: 0.014931
Iteration  1500 | Cost: 0.005641
Iteration  2000 | Cost: 0.003018
```
| Model Architecture | Train Acc (%) | Test Acc (%) |
| :--- | :---: | :---: |
| **Week 3: Shallow NN [30, 3, 1]** | %99.34 | %97.37 |
| **Week 4: Deep NN [30, 16, 8, 4, 1]** | %100.00 | %97.37 |