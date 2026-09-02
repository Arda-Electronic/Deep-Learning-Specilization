from typing import Tuple
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_kaggle_cancer_dataset(
    test_size: float = 0.2, random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Loads and preprocesses the Wisconsin Breast Cancer Dataset (Kaggle/UCI benchmark).
    
    Returns:
        X_train: (30, m_train)
        Y_train: (1, m_train)
        X_test:  (30, m_test)
        Y_test:  (1, m_test)
    """
    data = load_breast_cancer()
    x_raw: np.ndarray = data.data  # Shape: (569, 30)
    y_raw: np.ndarray = data.target  # Shape: (569,)

    # Train / Test Split
    x_train, x_test, y_train, y_test = train_test_split(
        x_raw, y_raw, test_size=test_size, random_state=random_state, stratify=y_raw
    )

    # Feature Scaling (Standardization is crucial for Gradient Descent)
    scaler: StandardScaler = StandardScaler()
    x_train_scaled: np.ndarray = scaler.fit_transform(x_train)
    x_test_scaled: np.ndarray = scaler.transform(x_test)

    # Reshape to Andrew Ng convention: (n_features, m_samples)
    X_train: np.ndarray = x_train_scaled.T
    Y_train: np.ndarray = y_train.reshape(1, -1)
    X_test: np.ndarray = x_test_scaled.T
    Y_test: np.ndarray = y_test.reshape(1, -1)

    return X_train, Y_train, X_test, Y_test