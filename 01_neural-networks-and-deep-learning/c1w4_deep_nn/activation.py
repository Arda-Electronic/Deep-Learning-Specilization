from typing import Tuple
import numpy as np


def sigmoid(z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes the Sigmoid activation of z and caches z for backpropagation.

    Mathematical Formula:
        A = 1 / (1 + exp(-z))

    Args:
        z: Input numpy array of arbitrary shape.

    Returns:
        Tuple containing:
        - a: Activation output of the same shape as z.
        - activation_cache: The input z, stored for computing backward gradients.
    """
    # Numerical stability clip to avoid overflow in exp
    z_clipped: np.ndarray = np.clip(z, -500.0, 500.0)
    a: np.ndarray = 1.0 / (1.0 + np.exp(-z_clipped))
    activation_cache: np.ndarray = z

    return a, activation_cache


def sigmoid_backward(da: np.ndarray, activation_cache: np.ndarray) -> np.ndarray:
    """
    Computes backward propagation for a single Sigmoid unit.

    Mathematical Formula:
        s = sigmoid(z)
        dZ = dA * s * (1 - s)

    Args:
        da: Post-activation gradient of arbitrary shape.
        activation_cache: Input z stored during forward propagation.

    Returns:
        dz: Gradient of the cost with respect to z, same shape as da.
    """
    z: np.ndarray = activation_cache
    z_clipped: np.ndarray = np.clip(z, -500.0, 500.0)
    s: np.ndarray = 1.0 / (1.0 + np.exp(-z_clipped))

    dz: np.ndarray = da * s * (1.0 - s)
    return dz


def relu(z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes the Rectified Linear Unit (ReLU) activation of z and caches z.

    Mathematical Formula:
        A = max(0, z)

    Args:
        z: Input numpy array of arbitrary shape.

    Returns:
        Tuple containing:
        - a: Activation output of the same shape as z.
        - activation_cache: The input z, stored for computing backward gradients.
    """
    a: np.ndarray = np.maximum(0.0, z)
    activation_cache: np.ndarray = z

    return a, activation_cache


def relu_backward(da: np.ndarray, activation_cache: np.ndarray) -> np.ndarray:
    """
    Computes backward propagation for a single ReLU unit.

    Mathematical Formula:
        dZ = dA if z > 0 else 0

    Args:
        da: Post-activation gradient of arbitrary shape.
        activation_cache: Input z stored during forward propagation.

    Returns:
        dz: Gradient of the cost with respect to z, same shape as da.
    """
    z: np.ndarray = activation_cache
    dz: np.ndarray = np.array(da, copy=True)

    # When z <= 0, the derivative of ReLU is 0
    dz[z <= 0.0] = 0.0

    return dz