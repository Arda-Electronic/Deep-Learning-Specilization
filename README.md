# Deep Learning Specialization — Portfolio & Implementations

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-Vectorized-013243.svg)](https://numpy.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

This repository contains independent implementations, modular mathematical frameworks, and custom benchmarks developed alongside **Andrew Ng's Deep Learning Specialization (Coursera / DeepLearning.AI)**.

Rather than storing basic assignment notebooks, every module is built as a **standalone, object-oriented, and vectorized Python package** tested on standard machine learning benchmark datasets.

---

## 🎯 Key Objectives

* **First-Principles Implementation:** Build core neural network architectures from scratch using pure **NumPy** without high-level autodiff frameworks.
* **Vectorized Architecture:** Eliminate explicit iteration loops (`for-loops`) in forward and backward passes via efficient matrix operations.
* **Clean Code Standards:** Object-oriented design (OOP), explicit type annotations (`typing`), docstrings, and modular structure.
* **Practical Benchmarking:** Validate scratch implementations against real-world binary and multi-class classification datasets.

---

## 🗺️ Curriculum Roadmap & Project Directory

### Course 1: Neural Networks and Deep Learning
| Week | Topic | Core Implementation | Dataset / Task | Status |
| :---: | :--- | :--- | :--- | :---: |
| **W2** | Logistic Regression as a Neural Network | Vectorized `LogisticRegressionScratch` | Breast Cancer Diagnosis | `Completed` |
| **W3** | Shallow Neural Networks | 1-Hidden Layer MLP (`Tanh` / `Sigmoid`) | Planar Flower Dataset | `In Progress` |
| **W4** | Deep L-Layer Neural Networks | Modular L-Layer Network with Cache | Binary Image Classification | `Planned` |

### Course 2: Improving Deep Neural Networks
| Week | Topic | Core Implementation | Key Technique | Status |
| :---: | :--- | :--- | :--- | :---: |
| **W1** | Practical Aspects of Deep Learning | Weight Initialization (He/Xavier), Dropout, L2 | Regularization Benchmark | `Planned` |
| **W2** | Optimization Algorithms | Adam, RMSprop, Momentum, Mini-batch GD | Optimization Visualizer | `Planned` |
| **W3** | Hyperparameter Tuning & Batch Norm | Batch Normalization Layer from Scratch | Deep Network Tuning | `Planned` |

### Course 3: Structuring Machine Learning Projects
| Focus Area | Key Concepts | Deliverable | Status |
| :--- | :--- | :--- | :---: |
| **ML Strategy** | Error Analysis, Ceiling Analysis, Distribution Mismatch | Diagnostic Error Analysis Report | `Planned` |

### Course 4: Convolutional Neural Networks (CNNs)
| Week | Topic | Architecture / Framework | Status |
| :--- | :--- | :--- | :---: |
| **W1-W2** | CNN Foundations & Residual Networks | Conv2D / Pooling from scratch & ResNet fine-tuning | `Planned` |
| **W3-W4** | Object Detection & Neural Style Transfer | YOLO Pipeline & Gram Matrix Style Transfer | `Planned` |

### Course 5: Sequence Models (NLP & Audio)
| Week | Topic | Architecture / Framework | Status |
| :--- | :--- | :--- | :---: |
| **W1-W2** | Recurrent Networks & Embeddings | RNN / LSTM Cell from scratch & Word2Vec / GloVe | `Planned` |
| **W3-W4** | Attention Mechanism & Transformers | Multi-Head Attention & Transformer Fine-Tuning | `Planned` |

---

## 📂 Repository Structure

```text
deep-learning-specialization/
│
├── 01-neural-networks-and-deep-learning/
│   ├── c1w2-logistic-regression/
│   │   ├── logistic_regression.py   # Vectorized NumPy classifier class
│   │   ├── demo.py                  # Training pipeline & evaluation script
│   │   ├── learning_curve.png       # Training cost visualization
│   │   └── README.md                # Mathematical derivations and results
│   │
│   ├── c1w3-shallow-neural-network/
│   └── c1w4-deep-neural-network/
│
├── 02-improving-deep-neural-networks/
├── 04-convolutional-neural-networks/
├── 05-sequence-models/
├── requirements.txt
└── README.md
```

---

## 🚀 Getting Started

### Prerequisites
* Python 3.11 or higher
* Virtual environment tool (`venv` or `conda`)

### Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Arda-Electronic/deep-learning-specialization.git
   cd deep-learning-specialization
   ```

2. **Create and activate a virtual environment:**
   * **Windows (Command Prompt / PowerShell):**
     ```bash
     python -m venv venv
     venv\Scripts\activate
     ```
   * **macOS / Linux:**
     ```bash
     python3 -m venv venv
     source venv/bin/activate
     ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run Course 1 Week 2 Demo:**
   ```bash
   cd 01-neural-networks-and-deep-learning/c1w2-logistic-regression
   python demo.py
   ```

---

## 🛠️ Tech Stack & Tooling

* **Language & Math:** Python, NumPy
* **Data Processing & Evaluation:** Scikit-Learn, Pandas
* **Visualization:** Matplotlib, Seaborn
* **Deep Learning Frameworks (Advanced Modules):** PyTorch / TensorFlow

---

## 📜 License & Academic Integrity

This project is licensed under the [MIT License](LICENSE). All implementations are original educational code developed for portfolio purposes, strictly adhering to Coursera and DeepLearning.AI Honor Code policies.