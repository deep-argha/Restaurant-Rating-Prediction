import numpy as np
from typing import Any, Dict, Tuple

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.tree import DecisionTreeRegressor


def train_models(
    X_train: Any,
    X_test: Any,
    y_train: Any,
    y_test: Any,
) -> Tuple[Any, Dict[str, Dict[str, Any]]]:
    """
    Train multiple regression models and compare their performance.

    This function:
    1. Trains Linear Regression, Decision Tree Regressor, and Random Forest Regressor.
    2. Predicts values on the test set.
    3. Calculates MAE, RMSE, and R² score.
    4. Prints a comparison table.
    5. Finds and returns the best model.

    Args:
        X_train: Training features.
        X_test: Testing features.
        y_train: Training target values.
        y_test: Testing target values.

    Returns:
        tuple: A tuple containing the best trained model and a dictionary of results.
    """
    # Create an empty dictionary to store the results of each model
    results: Dict[str, Dict[str, Any]] = {}

    # Define the models to train
    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree Regressor": DecisionTreeRegressor(random_state=42),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=100,
            random_state=42,
        ),
    }

    # A small inner helper to train, predict, and evaluate one model
    def evaluate_model(model_name: str, model: Any) -> None:
        """
        Train a model, make predictions, calculate performance metrics, and store them.
        """
        try:
            # Fit the model on the training data
            model.fit(X_train, y_train)

            # Use the trained model to predict the test set
            predictions = model.predict(X_test)

            # Calculate evaluation metrics
            mae = mean_absolute_error(y_test, predictions)
            rmse = np.sqrt(mean_squared_error(y_test, predictions))
            r2 = r2_score(y_test, predictions)

            # Save the results inside the dictionary
            results[model_name] = {
                "model": model,
                "mae": mae,
                "rmse": rmse,
                "r2": r2,
            }

        except Exception as error:
            # Raise a clear error if training or evaluation fails
            raise RuntimeError(f"Failed to train/evaluate {model_name}: {error}") from error

    # Train and evaluate each model one by one
    for model_name, model in models.items():
        evaluate_model(model_name, model)

    # Print a header for the comparison table
    print("\nModel Comparison")
    print("-" * 70)
    print(f"{'Model':<25} {'MAE':>10} {'RMSE':>10} {'R2':>10}")
    print("-" * 70)

    # Print the results for every model in a clean table format
    for model_name, metrics in results.items():
        print(
            f"{model_name:<25} "
            f"{metrics['mae']:>10.4f} "
            f"{metrics['rmse']:>10.4f} "
            f"{metrics['r2']:>10.4f}"
        )

    print("-" * 70)

    # Find the best model using the highest R² score
    best_model_name = max(results, key=lambda name: results[name]["r2"])
    best_model = results[best_model_name]["model"]

    # Print the best model name
    print(f"\nBest Model: {best_model_name}")
    print(f"Best R² Score: {results[best_model_name]['r2']:.4f}")

    # Return the best trained model and all results
    return best_model, results