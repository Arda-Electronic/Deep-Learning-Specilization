import numpy as np
from typing import Tuple, Dict, List, Optional

class ShallowNeuralNetwork:
    """
    Shallow Neural Network (1 hidden layer) built from scratch using NumPy.

    Architecture:
    -Layer 1 (Hiden Layer): Tanh activation function
    -Layer 2 (Output Layer): Sigmoid activation function    
    """

    def __init__(
            self, 
            n_h: int = 4, 
            learning_rate: float = 1.2, 
            num_iterations: int = 2000,
            random_state: Optional[int] = 42
    ):
        """
        Initialize the Shallow Neural Network with hyperparameters.

        Arguments:
        n_h -- Number of neurons in the hidden layer
        learning_rate -- Learning rate for gradient descent
        num_iterations -- Number of iterations for training
        print_cost -- Whether to print the cost during training
        random_state -- Seed for random number generation
        """
        self.n_h = n_h
        self.learning_rate = learning_rate
        self.num_iterations = num_iterations
        self.random_state = random_state
        self.parameters: Dict[str, np.ndarray] = {}
        self.costs: List[float] = []

    @staticmethod
    def _sigmoid(z):
        """
        Compute the sigmoid activation function.

        Arguments:
        z -- Input value or array

        Returns:
        Sigmoid of z
        """
        return 1 / (1 + np.exp(np.clip(-z, -500, 500)))  # Clip to avoid overflow in exp    

    @staticmethod
    def _tanh(z: np.ndarray) -> np.ndarray:
        """
        Compute the hyperbolic tangent activation function.

        Arguments:
        z -- Input value or array

        Returns:
        Hyperbolic tangent of z
        """
        return np.tanh(z)

    def _initialize_parameters(self, n_x: int, n_h: int, n_y: int):
        """
        Initialize the parameters of the neural network.

        Arguments:
        n_x -- Number of input features
        n_h -- Number of neurons in the hidden layer
        n_y -- Number of output neurons (1 for binary classification)
        """
        if self.random_state is not None:
            np.random.seed(self.random_state)

        w1: np.ndarray = np.random.randn(n_h, n_x) * 0.01
        b1: np.ndarray = np.zeros((n_h, 1))
        w2: np.ndarray = np.random.randn(n_y, n_h) * 0.01
        b2: np.ndarray = np.zeros((n_y, 1))

        self.parameters = {
            "W1": w1,
            "b1": b1,
            "W2": w2,
            "b2": b2,
        }

    def _forward_propagation(self, X: np.ndarray
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """
        Performs forward propagation through the network.

        Arguments:
        X -- Input data of shape (n_x, m)
    
        Returns:
        A2 -- The output of the second activation function (sigmoid)
        cache -- A dictionary containing intermediate values for backpropagation
    
        Computes forward pass:
        Z1 = W1 @ X + b1
        A1 = tanh(Z1)
        Z2 = W2 @ A1 + b2
        A2 = sigmoid(Z2)
        """
        
        W1 = self.parameters["W1"]  # "" and '' is same in python, but "" is more common for docstrings and comments, while '' is often used for string literals. In this case, both are used interchangeably to denote the keys in the parameters dictionary.
        b1 = self.parameters["b1"]
        W2 = self.parameters["W2"]
        b2 = self.parameters["b2"]

        Z1 = np.dot(W1, X) + b1
        A1 = np.tanh(Z1)
        Z2 = np.dot(W2, A1) + b2
        A2 = self._sigmoid(Z2)

        cache = {
            "Z1": Z1,
            "A1": A1,
            "Z2": Z2,
            "A2": A2
        }

        return A2, cache

    def _compute_cost(self, A2: np.ndarray, Y: np.ndarray
    ) -> float:
        """
        Compute the binary cross-entropy cost.

        Arguments:
        A2 -- The output of the second activation function (sigmoid)
        Y -- True labels of shape (1, m)

        Returns:
        cost -- The binary cross-entropy cost
        """
        m = Y.shape[1]
        epsilon = 1e-15
        A2_safe = np.clip(A2, epsilon, 1 - epsilon)
        logprobs = np.multiply(np.log(A2_safe), Y) + np.multiply(np.log(1 - A2_safe), 1 - Y)
        cost = -np.sum(logprobs) / m
        return float(np.squeeze(cost))

    def _backward_propagation(self, cache: Dict[str, np.ndarray], X: np.ndarray, Y: np.ndarray
    ) -> Dict[str, np.ndarray]:
        """
        Perform backward propagation to compute gradients.

        Arguments:
        cache -- A dictionary containing intermediate values from forward propagation
        X -- Input data of shape (n_x, m)
        Y -- True labels of shape (1, m)

        Returns:
        grads -- A dictionary containing gradients with respect to W1, b1, W2, b2
        """
        m = X.shape[1]
        W2 = self.parameters["W2"]
        A1 = cache["A1"]
        A2 = cache["A2"]

        dZ2 = A2 - Y
        dW2 = (1 / m) * np.dot(dZ2, A1.T)
        db2 = (1 / m) * np.sum(dZ2, axis=1, keepdims=True)

        dZ1 = np.dot(W2.T, dZ2) * (1 - np.power(A1, 2))
        dW1 = (1 / m) * np.dot(dZ1, X.T)
        db1 = (1 / m) * np.sum(dZ1, axis=1, keepdims=True)

        grads = {
            "dW1": dW1,
            "db1": db1,
            "dW2": dW2,
            "db2": db2
        }

        return grads

    def _update_parameters(self, grads: Dict[str, np.ndarray]):
        """
        Update the parameters of the neural network using gradient descent.

        Arguments:
        grads -- A dictionary containing gradients with respect to W1, b1, W2, b2
        """
        for param, grad in {
            "W1": "dW1",
            "b1": "db1",
            "W2": "dW2",
            "b2": "db2",
        }.items():
            self.parameters[param] -= self.learning_rate * grads[grad]

    def fit(self, X: np.ndarray, Y: np.ndarray, print_cost: bool = False):
        """
        Train the neural network using gradient descent.

        Arguments:
        X -- Training data of shape (n_x, m)
        Y -- True labels of shape (1, m)
        print_cost -- If True, print the cost every 1000 iterations
        """
        n_x = X.shape[0]
        n_y = Y.shape[0]

        self._initialize_parameters(n_x, self.n_h, n_y)

        for i in range(1, self.num_iterations+1):
            A2, cache = self._forward_propagation(X)
            cost = self._compute_cost(A2, Y)
            grads = self._backward_propagation(cache, X, Y)
            self._update_parameters(grads)

            if i % 100 == 0 or i == 1:
                self.costs.append(cost)
                if print_cost and (i % 500 == 0 or i == 1 or i == self.num_iterations):
                    print(f"Cost after iteration {i}: {cost}")

        return self

    def predict(self, X: np.ndarray
    ) -> np.ndarray:
        """
        Make predictions using the trained neural network.

        Arguments:
        X -- Input data of shape (n_x, m)

        Returns:
        predictions -- Predicted labels of shape (1, m)
        """
        A2, _ = self._forward_propagation(X)    # _ is used to ignore the cache returned by _forward_propagation since we only need A2 for predictions.
        predictions = (A2 > 0.5).astype(int)
        return predictions

    def evaluate(self, X: np.ndarray, Y: np.ndarray
    ) -> float:
        """
        Evaluate the model's accuracy on the given dataset.

        Arguments:
        X -- Input data of shape (n_x, m)
        Y -- True labels of shape (1, m)

        Returns:
        accuracy -- Classification accuracy as a percentage
        """
        predictions = self.predict(X)
        accuracy = np.mean(predictions == Y) * 100
        return accuracy