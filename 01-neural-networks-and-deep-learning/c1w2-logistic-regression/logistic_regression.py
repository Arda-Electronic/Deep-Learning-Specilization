import numpy as np
from typing import Tuple, Dict, List, Optional


class LogisticRegressionScratch:
    """
    Vectorized Logistic Regression classifier built from scratch using NumPy.
    Structured with a Single-Layer Neural Network mindset.
    """


    def __init__(
        self,
        learning_rate: float = 0.005,
        num_iterations: int = 2000,
        print_cost: bool = True,
    ):
        self.learning_rate = learning_rate
        self.num_iterations = num_iterations
        self.print_cost = print_cost
        self.w: Optional[np.ndarray] = None
        self.b: float = 0.0
        self.costs: List[float] = []


    """
    Reason for using of staticmethod is that the sigmoid function does not depend on any instance-specific data or attributes. 
    It is a mathematical function that can be computed solely based on its input, making it a good candidate for a static method. 
    By using @staticmethod, we indicate that this method can be called on the class itself without needing to create an instance of the class. 
    This can improve code organization and clarity, as it separates utility functions from instance-specific behavior.
    """
    @staticmethod 
    def sigmoid(z: np.ndarray) -> np.ndarray:
        """
        Compute the sigmoid activation function with numerical stability clipping.
        """
        z_clipped = np.clip(z, -500, 500)   #Clip to avoid overflow in exp
        return 1.0 / (1.0 + np.exp(-z_clipped))


    def _initialize_parameters(self, dim: int) -> None:
        """
        Initialize weight vector w to zeros of shape (dim, 1) and bias b to 0.0.
        Zero initialization is mathematically valid for Logistic Regression 
        because the binary cross-entropy cost function is convex.
        """
        self.w = np.zeros((dim, 1), dtype=np.float64)
        self.b = 0.0


    def _propagate(
        self, X: np.ndarray, Y: np.ndarray
    ) -> Tuple[Dict[str, np.ndarray], float]:   #The reason for using Tuple[Dict[str, np.ndarray], float] is that the method returns two values: a dictionary containing gradients and a float representing the cost.
        """
        Compute Forward Propagation (Cost) and Backward Propagation (Gradients).

        Arguments:
        X -- Feature matrix of shape (n_x, m)
        Y -- Ground truth label vector of shape (1, m)

        Returns:
        grads -- Dictionary containing 'dw' (n_x, 1) and 'db' (scalar)
        cost  -- Negative log-likelihood (Binary Cross-Entropy) cost
        """
        m = X.shape[1]

        # 1. Forward Propagation
        # Linear combination: Z = w^T * X + b
        Z = np.dot(self.w.T, X) + self.b
        # Activation: A = sigmoid(Z)
        A = self.sigmoid(Z)

        # Binary Cross-Entropy Cost
        epsilon = 1e-15
        A_safe = np.clip(A, epsilon, 1.0 - epsilon)
        cost = -(1.0 / m) * np.sum(
            Y * np.log(A_safe) + (1.0 - Y) * np.log(1.0 - A_safe)
        )
        cost = float(np.squeeze(cost))

        # 2. Backward Propagation (Vectorized Gradients)
        dZ = A - Y
        dw = (1.0 / m) * np.dot(X, dZ.T)
        db = float((1.0 / m) * np.sum(dZ))

        grads = {"dw": dw, "db": db}
        return grads, cost


    def fit(self, X: np.ndarray, Y: np.ndarray) -> "LogisticRegressionScratch": #-> "LogisticRegressionScratch" indicates that the method returns an instance of the LogisticRegressionScratch class itself, allowing for method chaining or further operations on the trained model.
        """
        Optimize model parameters (w, b) using Batch Gradient Descent.

        Arguments:
        X -- Training data of shape (n_x, m)
        Y -- Training labels of shape (1, m)
        """
        n_x, m = X.shape
        self._initialize_parameters(n_x)
        self.costs = []

        for i in range(self.num_iterations):
            grads, cost = self._propagate(X, Y)

            # Parameter Updates
            self.w -= self.learning_rate * grads["dw"]
            self.b -= self.learning_rate * grads["db"]

            # Record cost history every 100 iterations
            if i % 100 == 0:
                self.costs.append(cost)
                if self.print_cost:
                    print(f"Cost after iteration {i:5d}: {cost:.6f}")

        return self


    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Compute predicted probabilities of shape (1, m).
        """
        return self.sigmoid(np.dot(self.w.T, X) + self.b)


    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """
        Predict binary labels (0 or 1) based on a decision threshold.
        """
        probabilities = self.predict_proba(X)
        return (probabilities >= threshold).astype(int)


    def evaluate(self, X: np.ndarray, Y: np.ndarray) -> float:
        """
        Compute classification accuracy percentage.
        """
        predictions = self.predict(X)
        accuracy = 100.0 - float(np.mean(np.abs(predictions - Y)) * 100.0)
        return accuracy