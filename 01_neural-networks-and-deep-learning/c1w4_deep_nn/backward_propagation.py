from typing import Dict, List, Literal, Tuple
import numpy as np
try:
    from .activation import relu_backward, sigmoid_backward
except (ImportError, ValueError):
    from activation import relu_backward, sigmoid_backward 

# Type Aliases for Cache structures
LinearCache = Tuple[np.ndarray, np.ndarray, np.ndarray]  # (A_prev, W, b)
ActivationCache = np.ndarray  # Z
LayerCache = Tuple[LinearCache, ActivationCache]  # ((A_prev, W, b), Z)


def linear_backward(
    dZ: np.ndarray, linear_cache: LinearCache
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes the linear portion of backward propagation for a single layer (layer l).

    Mathematical Formulas:
        dW^[l] = (1 / m) * dZ^[l] @ (A^[l-1])^T
        db^[l] = (1 / m) * sum(dZ^[l], axis=1, keepdims=True)
        dA^[l-1] = (W^[l])^T @ dZ^[l]

    Args:
        dZ: Gradient of the cost with respect to the linear output of current layer (layer l).
        linear_cache: Tuple of values (A_prev, W, b) coming from the forward propagation in the current layer.

    Returns:
        Tuple containing:
        - dA_prev: Gradient of the cost with respect to the activation of the previous layer (l-1), same shape as A_prev.
        - dW: Gradient of the cost with respect to W (current layer l), same shape as W.
        - db: Gradient of the cost with respect to b (current layer l), same shape as b.
    """
    A_prev, W, b = linear_cache
    m: int = A_prev.shape[1]

    dW: np.ndarray = (1.0 / m) * np.dot(dZ, A_prev.T)
    db: np.ndarray = (1.0 / m) * np.sum(dZ, axis=1, keepdims=True)
    dA_prev: np.ndarray = np.dot(W.T, dZ)

    # Matrix shape assertions
    assert (
        dA_prev.shape == A_prev.shape
    ), f"dA_prev shape {dA_prev.shape} != A_prev shape {A_prev.shape}"
    assert dW.shape == W.shape, f"dW shape {dW.shape} != W shape {W.shape}"
    assert db.shape == b.shape, f"db shape {db.shape} != b shape {b.shape}"

    return dA_prev, dW, db


def linear_activation_backward(
    dA: np.ndarray,
    cache: LayerCache,
    activation: Literal["sigmoid", "relu"],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes the backward propagation for the LINEAR -> ACTIVATION layer.

    Args:
        dA: Post-activation gradient for current layer l.
        cache: Tuple of (linear_cache, activation_cache) stored for computing backward propagation.
        activation: The activation function used in this layer ("sigmoid" or "relu").

    Returns:
        Tuple containing:
        - dA_prev: Gradient of the cost with respect to the activation of the previous layer (l-1).
        - dW: Gradient of the cost with respect to W (current layer l).
        - db: Gradient of the cost with respect to b (current layer l).
    """
    linear_cache, activation_cache = cache

    if activation == "relu":
        dZ: np.ndarray = relu_backward(dA, activation_cache)
    elif activation == "sigmoid":
        dZ = sigmoid_backward(dA, activation_cache)
    else:
        raise ValueError(
            f"Unsupported activation function '{activation}'. Choose 'relu' or 'sigmoid'."
        )

    dA_prev, dW, db = linear_backward(dZ, linear_cache)
    return dA_prev, dW, db


def L_model_backward(
    AL: np.ndarray,
    Y: np.ndarray,
    caches: List[LayerCache],
) -> Dict[str, np.ndarray]:
    """
    Computes the backward propagation for the [LINEAR->RELU] * (L-1) -> [LINEAR->SIGMOID] network.

    Args:
        AL: Probability vector, output of the forward propagation (L_model_forward()), shape (1, number of examples).
        Y: True label vector (containing 0 if non-cat, 1 if cat / binary classes), shape (1, number of examples).
        caches: List of caches containing every cache of linear_activation_forward() with "relu" or "sigmoid" (total of L caches).

    Returns:
        grads: A dictionary with the gradients:
               grads["dA" + str(l)] = ...
               grads["dW" + str(l)] = ...
               grads["db" + str(l)] = ...
    """
    grads: Dict[str, np.ndarray] = {}
    num_layers: int = len(caches)  # L
    m: int = AL.shape[1]
    Y = Y.reshape(AL.shape)

    # Initializing backpropagation derivative of cost with respect to AL
    eps: float = 1e-15
    AL_clipped: np.ndarray = np.clip(AL, eps, 1.0 - eps)
    dAL: np.ndarray = -(
        np.divide(Y, AL_clipped) - np.divide(1.0 - Y, 1.0 - AL_clipped)
    )

    # Layer L (Output layer: SIGMOID -> LINEAR)
    current_cache: LayerCache = caches[num_layers - 1]
    (
        grads[f"dA{num_layers - 1}"],
        grads[f"dW{num_layers}"],
        grads[f"db{num_layers}"],
    ) = linear_activation_backward(
        dA=dAL, cache=current_cache, activation="sigmoid"
    )

    # Loop from l = L-2 down to 0 (Hidden layers: RELU -> LINEAR)
    for l in reversed(range(num_layers - 1)):
        current_cache = caches[l]
        dA_prev_temp, dW_temp, db_temp = linear_activation_backward(
            dA=grads[f"dA{l + 1}"],
            cache=current_cache,
            activation="relu",
        )
        grads[f"dA{l}"] = dA_prev_temp
        grads[f"dW{l + 1}"] = dW_temp
        grads[f"db{l + 1}"] = db_temp

    return grads