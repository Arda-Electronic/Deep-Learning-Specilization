from typing import Dict, List, Optional
import numpy as np
try:
    from .forward_propagation import L_model_forward
    from .backward_propagation import L_model_backward
except (ImportError, ValueError):
    from forward_propagation import L_model_forward
    from backward_propagation import L_model_backward


class DeepNeuralNetwork:
    """
    L-Layer Deep Neural Network for Binary Classification.

    Architecture:
        [LINEAR -> RELU] * (L-1) -> [LINEAR -> SIGMOID]
    """

    def __init__(
        self,
        layer_dims: List[int],
        learning_rate: float = 0.0075,
        num_iterations: int = 3000,
        random_state: Optional[int] = 42,
    ) -> None:
        """
        Args:
            layer_dims: List containing the dimensions of each layer (e.g., [30, 20, 10, 1]).
            learning_rate: Learning rate of the gradient descent update rule.
            num_iterations: Number of iterations of the optimization loop.
            random_state: Seed for reproducible weight initialization.
        """
        self.layer_dims: List[int] = layer_dims
        self.learning_rate: float = learning_rate
        self.num_iterations: int = num_iterations
        self.random_state: Optional[int] = random_state
        self.parameters: Dict[str, np.ndarray] = {}
        self.costs: List[float] = []

    def _initialize_parameters(self) -> None:
        """
        Initializes parameters using He/Xavier variance scaling to prevent
        vanishing/exploding gradients in deep architectures.
        
        Formula:
            W^[l] ~ N(0, 1) / sqrt(n^[l-1])
            b^[l] = 0
        """
        if self.random_state is not None:
            np.random.seed(self.random_state)

        num_layers: int = len(self.layer_dims)
        for l in range(1, num_layers):
            # Scale by sqrt(layer_dims[l-1]) for numerical stability across deep layers
            self.parameters[f"W{l}"] = (
                np.random.randn(self.layer_dims[l], self.layer_dims[l - 1])
                / np.sqrt(self.layer_dims[l - 1])
            )
            self.parameters[f"b{l}"] = np.zeros((self.layer_dims[l], 1))

    @staticmethod
    def _compute_cost(AL: np.ndarray, Y: np.ndarray) -> float:
        """
        Computes Binary Cross-Entropy cost function.

        Mathematical Formula:
            J = - (1 / m) * sum(Y * log(AL) + (1 - Y) * log(1 - AL))
        """
        m: int = Y.shape[1]
        eps: float = 1e-15
        al_clipped: np.ndarray = np.clip(AL, eps, 1.0 - eps)

        logprobs: np.ndarray = np.multiply(Y, np.log(al_clipped)) + np.multiply(
            1.0 - Y, np.log(1.0 - al_clipped)
        )
        cost: float = float(-np.sum(logprobs) / m)
        return float(np.squeeze(cost))

    def _update_parameters(self, grads: Dict[str, np.ndarray]) -> None:
        """Updates parameters using standard Gradient Descent."""
        num_layers: int = len(self.layer_dims)
        for l in range(1, num_layers):
            self.parameters[f"W{l}"] -= self.learning_rate * grads[f"dW{l}"]
            self.parameters[f"b{l}"] -= self.learning_rate * grads[f"db{l}"]

    def fit(
        self, X: np.ndarray, Y: np.ndarray, print_cost: bool = True
    ) -> "DeepNeuralNetwork":
        """
        Trains the L-layer neural network on input data.

        Args:
            X: Training data matrix of shape (n_x, m).
            Y: True label vector of shape (1, m).
            print_cost: If True, prints cost progress.

        Returns:
            self: The trained DeepNeuralNetwork instance.
        """
        # Ensure layer_dims matches input feature count
        assert (
            self.layer_dims[0] == X.shape[0]
        ), f"layer_dims[0] ({self.layer_dims[0]}) must equal input features ({X.shape[0]})"
        assert (
            self.layer_dims[-1] == Y.shape[0]
        ), f"layer_dims[-1] ({self.layer_dims[-1]}) must equal output classes ({Y.shape[0]})"

        self._initialize_parameters()

        for i in range(1, self.num_iterations + 1):
            # 1. Forward Propagation
            al, caches = L_model_forward(X, self.parameters)

            # 2. Compute Cost
            cost: float = self._compute_cost(al, Y)

            # 3. Backward Propagation
            grads: Dict[str, np.ndarray] = L_model_backward(al, Y, caches)

            # 4. Update Parameters
            self._update_parameters(grads)

            # Record & Log Costs
            if i % 100 == 0 or i == 1:
                self.costs.append(cost)
                if print_cost and (i % 500 == 0 or i == 1 or i == self.num_iterations):
                    print(f"Iteration {i:5d} | Cost: {cost:.6f}")

        return self

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """
        Generates binary predictions using forward propagation.

        Args:
            X: Input matrix of shape (n_x, m).
            threshold: Probability threshold for positive class (default: 0.5).

        Returns:
            Binary predictions array of shape (1, m).
        """
        al, _ = L_model_forward(X, self.parameters)
        return (al > threshold).astype(int)

    def evaluate(self, X: np.ndarray, Y: np.ndarray) -> float:
        """Calculates prediction accuracy percentage."""
        predictions: np.ndarray = self.predict(X)
        accuracy: float = float(np.mean(predictions == Y) * 100.0)
        return accuracy