from typing import Dict, List, Literal, Tuple
import numpy as np
try:
    from .activation import relu, sigmoid
except (ImportError, ValueError):
    from activation import relu, sigmoid

# Type Aliases for Cache structures
LinearCache = Tuple[np.ndarray, np.ndarray, np.ndarray]  # (A_prev, W, b)
ActivationCache = np.ndarray  # Z
LayerCache = Tuple[LinearCache, ActivationCache]  # ((A_prev, W, b), Z)


def linear_forward(
    A: np.ndarray, W: np.ndarray, b: np.ndarray
) -> Tuple[np.ndarray, LinearCache]:
    """
    Computes the linear part of a layer's forward propagation.

    Mathematical Formula:
        Z = W @ A + b

    Args:
        A: Activations from previous layer (or input data X), shape (size of previous layer, number of examples).
        W: Weights matrix, shape (size of current layer, size of previous layer).
        b: Bias vector, shape (size of current layer, 1).

    Returns:
        Tuple containing:
        - Z: Pre-activation parameter, shape (size of current layer, number of examples).
        - linear_cache: A tuple containing (A, W, b), stored for computing backprop efficiently.
    """
    Z: np.ndarray = np.dot(W, A) + b

    # Assert matrix shape correctness
    assert Z.shape == (
        W.shape[0],
        A.shape[1],
    ), f"Z shape {Z.shape} does not match expected {(W.shape[0], A.shape[1])}"

    linear_cache: LinearCache = (A, W, b)
    return Z, linear_cache


def linear_activation_forward(
    A_prev: np.ndarray,
    W: np.ndarray,
    b: np.ndarray,
    activation: Literal["sigmoid", "relu"],
) -> Tuple[np.ndarray, LayerCache]:
    """
    Computes the forward propagation for the LINEAR -> ACTIVATION layer.

    Args:
        A_prev: Activations from previous layer, shape (size of previous layer, number of examples).
        W: Weights matrix, shape (size of current layer, size of previous layer).
        b: Bias vector, shape (size of current layer, 1).
        activation: Activation function identifier ("sigmoid" or "relu").

    Returns:
        Tuple containing:
        - A: Post-activation output, shape (size of current layer, number of examples).
        - cache: A tuple of (linear_cache, activation_cache) stored for backward propagation.
    """
    Z, linear_cache = linear_forward(A_prev, W, b)

    if activation == "sigmoid":
        A, activation_cache = sigmoid(Z)
    elif activation == "relu":
        A, activation_cache = relu(Z)
    else:
        raise ValueError(
            f"Unsupported activation function '{activation}'. Choose 'relu' or 'sigmoid'."
        )

    assert A.shape == (
        W.shape[0],
        A_prev.shape[1],
    ), f"A shape {A.shape} does not match expected {(W.shape[0], A_prev.shape[1])}"

    cache: LayerCache = (linear_cache, activation_cache)
    return A, cache


def L_model_forward(
    X: np.ndarray, parameters: Dict[str, np.ndarray]
) -> Tuple[np.ndarray, List[LayerCache]]:
    """
    Computes forward propagation for an L-layer deep neural network:
    [LINEAR -> RELU] * (L-1) -> [LINEAR -> SIGMOID]

    Args:
        X: Input data matrix, shape (input feature size, number of examples).
        parameters: Dictionary containing weights and biases ("W1", "b1", ..., "WL", "bL").

    Returns:
        Tuple containing:
        - AL: Activation value of the output layer (final prediction probabilities), shape (1, number of examples).
        - caches: List of caches containing every cache of linear_activation_forward() (total of L caches).
    """
    caches: List[LayerCache] = []
    A: np.ndarray = X
    # Total number of layers in the neural network (len(parameters) // 2 since each layer has W and b)
    num_layers: int = len(parameters) // 2

    # Layers 1 to L-1: LINEAR -> RELU
    for l in range(1, num_layers):
        A_prev: np.ndarray = A
        A, cache = linear_activation_forward(
            A_prev=A_prev,
            W=parameters[f"W{l}"],
            b=parameters[f"b{l}"],
            activation="relu",
        )
        caches.append(cache)

    # Output Layer L: LINEAR -> SIGMOID
    AL, cache = linear_activation_forward(
        A_prev=A,
        W=parameters[f"W{num_layers}"],
        b=parameters[f"b{num_layers}"],
        activation="sigmoid",
    )
    caches.append(cache)

    assert AL.shape == (
        1,
        X.shape[1],
    ), f"AL shape {AL.shape} does not match expected output shape {(1, X.shape[1])}"

    return AL, caches