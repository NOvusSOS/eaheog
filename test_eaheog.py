"""
Test script for eaheog SDK using a simple Random Forest model on synthetic data.
"""
import os
import sys
import subprocess

# Ensure scikit-learn is installed for the dummy model
try:
    import sklearn
except ImportError:

    print("Installing scikit-learn for the test...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "scikit-learn"])

from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from eaheog import EOGHPOClient
 
def main():
    print("1. Generating synthetic data...")
    # Create a classification dataset
    X, y = make_classification(
        n_samples=1000,
        n_features=20,
        n_informative=10,
        random_state=42
    )

    # Define the objective function (the model training loop)
    def objective_function(config):
        # Extract hyperparameters
        # Note: We cast to int because the optimizer might return floats
        n_estimators = int(config['n_estimators'])
        max_depth = int(config['max_depth'])
        min_samples_split = float(config['min_samples_split'])

        # Initialize model
        clf = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            random_state=42,
            n_jobs=-1
        )

        # Evaluate using 3-fold cross-validation
        scores = cross_val_score(clf, X, y, cv=3)
        return scores.mean()

    print("2. Initializing Client...")
    # This will prompt for login if API key is not found in env vars or local storage
    client = EOGHPOClient()

    # Define search space
    search_space = {
        "n_estimators": (10, 200),
        "max_depth": (2, 30),
        "min_samples_split": (0.1, 1.0)
    }

    print("3. Estimating Cost & Planning...")
    # This will automatically open the pricing calculator
    client.estimate_cost(n_iterations=5, search_space=search_space)

    print("4. Starting Optimization (5 iterations)...")
    best = client.optimize(
        objective_function=objective_function,
        search_space=search_space,
        n_iterations=5,  # Small number for quick testing
        maximize=True
    )

    print(f"\n✅ Test Complete! Best Score: {best['score']:.4f}")

if __name__ == "__main__":
    main()