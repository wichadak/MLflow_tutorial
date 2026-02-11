# Import necessary libraries
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
import numpy as np

# --- MLflow Imports ---
import mlflow
import mlflow.sklearn

def train_and_evaluate_autolog():
    """
    Uses MLflow's autologging feature, which is the modern and future-proof
    way to log experiments.
    """
    # 1. ENABLE AUTOLOGGING
    # This single line replaces all the manual mlflow.log_* calls.
    # It must be called *before* you train the model.
    mlflow.sklearn.autolog()

    # Load the Breast Cancer dataset
    cancer = load_breast_cancer()
    X = pd.DataFrame(cancer.data, columns=cancer.feature_names)
    y = pd.Series(cancer.target).map({i: name for i, name in enumerate(cancer.target_names)})

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # --- MLflow Experiment Setup ---
    mlflow.set_experiment("Breast Cancer Classification Tuning")

    # --- Hyperparameter Tuning Loop ---
    c_values = np.arange(0.1, 1.1, 0.1)

    for c_param in c_values:
        # Start a new MLflow run. Autolog will handle the rest.
        with mlflow.start_run(run_name=f"run_C_{c_param:.1f}"):
            print(f"\n" + "="*50)
            print(f"      RUNNING EXPERIMENT FOR C = {c_param:.1f}")
            print("="*50)

            # --- Train the Model ---
            # MLflow autolog automatically captures the parameters here (C, solver, etc.)
            model = LogisticRegression(C=c_param, solver="lbfgs", max_iter=300)
            
            # When .fit() is called, autolog automatically logs training metrics.
            model.fit(X_train, y_train)

            # Make predictions
            y_pred = model.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)
            
            # When the 'with' block ends, autolog will automatically:
            # 1. Log the final test metrics (accuracy, f1, etc.).
            # 2. Log the trained model.
            # 3. Log several default plots, including a confusion matrix.
            
            print(f"Accuracy: {accuracy:.4f}")
            print(f"--- MLflow Run Logged Automatically! Check the MLflow UI. ---")


if __name__ == "__main__":
    train_and_evaluate_autolog()
