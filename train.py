# train.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix
from sklearn.datasets import load_iris

def train():
    # Load the Iris dataset from sklearn
    iris = load_iris()
    X = pd.DataFrame(iris.data, columns=iris.feature_names)
    # The original CSV used species names, so we map the integer targets back to names
    target_map = {0: 'setosa', 1: 'versicolor', 2: 'virginica'}

    y = pd.Series(iris.target).map(target_map)

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # --- Hyperparameters ---
    C = 0.2 
    solver = "lbfgs"
    
    # Train the model
    model = LogisticRegression(C=C, solver=solver, max_iter=200)
    model.fit(X_train, y_train)

    # Evaluate the model
    y_pred = model.predict(X_test)
    
    # --- Calculate Metrics ---
    accuracy = accuracy_score(y_test, y_pred)
    # Use 'weighted' average for multi-class classification to account for class imbalance
    precision = precision_score(y_test, y_pred, average='weighted')
    recall = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')

    print("--- Model Evaluation Metrics ---")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision (Weighted): {precision:.4f}")
    print(f"Recall (Weighted): {recall:.4f}")
    print(f"F1-Score (Weighted): {f1:.4f}")

if __name__ == "__main__":
    train()
