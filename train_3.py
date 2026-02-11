# Import necessary libraries
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import numpy as np

def train_and_evaluate():
    """
    Loads breast cancer data, trains a model, and evaluates it with multiple metrics
    and a confusion matrix.
    """
    # 1. Load the Breast Cancer dataset
    cancer = load_breast_cancer()
    X = pd.DataFrame(cancer.data, columns=cancer.feature_names)
    # Map target numbers to species names for clarity
    y = pd.Series(cancer.target).map({i: name for i, name in enumerate(cancer.target_names)})
    class_names = cancer.target_names

    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # --- Hyperparameters ---
    # define a list of c to test
    c_values = np.arange(0.1, 1.1, 0.1) # Creates [0.1, 0.2, ..., 1.0]
    solver = "lbfgs"

    for C in c_values:
        # Train the Logistic Regression model
        model = LogisticRegression(C=C, solver=solver, max_iter=300)
        model.fit(X_train, y_train)

        # Make predictions on the test set
        y_pred = model.predict(X_test)

        # --- 1. Calculate and Print Metrics ---
        
        # Using 'weighted' average is good for multi-class problems to account for class imbalance
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted')
        recall = recall_score(y_test, y_pred, average='weighted')
        f1 = f1_score(y_test, y_pred, average='weighted')

        print("--- Overall Metrics ---")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Precision (Weighted): {precision:.4f}")
        print(f"Recall (Weighted): {recall:.4f}")
        print(f"F1-Score (Weighted): {f1:.4f}")
        print("\n" + "="*40 + "\n")

        # The classification report provides a detailed breakdown per class
        print("--- Classification Report ---")
        print(classification_report(y_test, y_pred, target_names=class_names))

        # --- 2. Generate and Save the Confusion Matrix Plot ---
        
        # Calculate the confusion matrix
        cm = confusion_matrix(y_test, y_pred, labels=model.classes_)
        
        # Create a DataFrame for better visualization with Seaborn
        cm_df = pd.DataFrame(cm,
                            index = model.classes_, 
                            columns = model.classes_)

        # Plot the heatmap
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm_df, annot=True, fmt='d', cmap='Blues', cbar=False)
        plt.title('Confusion Matrix', fontsize=16)
        plt.ylabel('Actual Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.tight_layout()

        # Save the plot to a file for display
        # This is required for the 'image' output mode
        plt.savefig(f'C_{C:.4f}' + '_output.png')


if __name__ == "__main__":
    train_and_evaluate()
