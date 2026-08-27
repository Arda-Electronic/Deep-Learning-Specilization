import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Import custom classifier directly from the local logistic_regression module
from logistic_regression import LogisticRegressionScratch


def main():
    # 1. Load Binary Classification Dataset
    data = load_breast_cancer() #Load the breast cancer dataset scikit-learn provides, which is a binary classification dataset with features and labels.
    X_raw, y_raw = data.data, data.target #X_raw contains the features (input data), and y_raw contains the corresponding binary labels (0 or 1) indicating the class of each sample.

    # 2. Train / Test Split (Stratified to preserve class distribution)
    X_train_raw, X_test_raw, y_train_raw, y_test_raw = train_test_split(
        X_raw, y_raw, test_size=0.20, random_state=42, stratify=y_raw
    )
    """
    The train_test_split function from scikit-learn is used to split the dataset into training and testing sets.
    - test_size=0.20 indicates that 20% of the data will be used for testing, and the remaining 80% will be used for training.
    - random_state=42 ensures reproducibility of the split.
    - stratify=y_raw ensures that the class distribution in the training and testing sets is similar to that of the original dataset, which is important for imbalanced datasets.
    """

    # 3. Feature Scaling (Standardization: zero mean, unit variance)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw)
    X_test_scaled = scaler.transform(X_test_raw)
    """
    StandardScaler standardizes features by removing the mean and scaling to unit variance.
    - fit_transform is applied to the training data to compute the mean and standard deviation, and then it transforms the training data accordingly.
    - transform is applied to the test data using the same mean and standard deviation computed from the training data to ensure that the test data is scaled in the same way.
    This step is crucial for gradient-based optimization algorithms, as it helps in faster convergence and better performance of the model.
    !!! Note: The test data do not apply fit_transform because we want to use the same scaling parameters (mean and std) as the training data to avoid data leakage.
    """

    # 4. Transpose matrices to match Course Shape Conventions:
    # Features -> Rows (n_x), Samples -> Columns (m)
    X_train = X_train_scaled.T  # Shape: (n_x, m_train)
    y_train = y_train_raw.reshape(1, -1)  # Shape: (1, m_train)
    X_test = X_test_scaled.T  # Shape: (n_x, m_test)
    y_test = y_test_raw.reshape(1, -1)  # Shape: (1, m_test)

    print(f"Dataset Loaded Successfully:")
    print(f"  X_train shape : {X_train.shape} (Features x Training Examples)")
    print(f"  y_train shape : {y_train.shape}")
    print(f"  X_test shape  : {X_test.shape} (Features x Test Examples)")
    print(f"  y_test shape  : {y_test.shape}")
    print("-" * 50)

    # 5. Model Initialization and Training
    model = LogisticRegressionScratch(
        learning_rate=0.05,
        num_iterations=2000,
        print_cost=True
    )
    model.fit(X_train, y_train)

    # 6. Quantitative Evaluation
    train_acc = model.evaluate(X_train, y_train)
    test_acc = model.evaluate(X_test, y_test)

    print("-" * 50)
    print(f"Final Train Accuracy: {train_acc:.2f}%")
    print(f"Final Test Accuracy : {test_acc:.2f}%")

    # 7. Visualize and Save Learning Curve
    iterations = [i * 100 for i in range(len(model.costs))]
    plt.figure(figsize=(8, 5))
    plt.plot(iterations, model.costs, marker="o", color="#1f77b4", linewidth=2)
    plt.title("Learning Curve: Binary Cross-Entropy Cost vs. Iterations")
    plt.xlabel("Iterations")
    plt.ylabel("Cost")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig("learning_curve.png")
    print("\nSaved cost curve to 'learning_curve.png' (ready for README embedding).")
    plt.show()


if __name__ == "__main__": 
    main()
"""
__name__ == "__main__" is a common Python idiom that checks whether the script is being run directly (as opposed to being imported as a module). 
If the script is run directly, it calls the main() function to execute the program.
"""   