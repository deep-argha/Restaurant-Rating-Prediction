from pathlib import Path
from typing import Any, Dict, List

import joblib
import pandas as pd


def _get_project_root() -> Path:
    return Path(__file__).resolve().parent.parent

def load_model() -> Any:
    """
    Load the trained model from the models folder.

    Returns:
        Any: The trained machine learning model.

    Raises:
        FileNotFoundError: If the model file does not exist.
        RuntimeError: If the model cannot be loaded.
    """
    project_root = _get_project_root()
    model_path = project_root / "models" / "best_model.pkl"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found at {model_path}. Please train and save the model first."
        )

    try:
        model = joblib.load(model_path)
        return model
    except Exception as error:
        raise RuntimeError(f"Failed to load the trained model: {error}") from error


def load_label_encoders() -> Dict[str, Any]:
    """
    Load the saved label encoders from the models folder.

    Returns:
        Dict[str, Any]: A dictionary of fitted LabelEncoder objects.

    Raises:
        FileNotFoundError: If the encoder file does not exist.
        RuntimeError: If the encoders cannot be loaded.
    """
    project_root = _get_project_root()
    encoders_path = project_root / "models" / "label_encoders.pkl"

    if not encoders_path.exists():
        raise FileNotFoundError(
            f"Label encoder file not found at {encoders_path}. Please train and save the model first."
        )

    try:
        label_encoders = joblib.load(encoders_path)
        return label_encoders
    except Exception as error:
        raise RuntimeError(f"Failed to load label encoders: {error}") from error


def load_feature_names() -> List[str]:
    """
    Load the saved feature names from the models folder.

    Returns:
        List[str]: The feature column names used during training.

    Raises:
        FileNotFoundError: If the feature names file does not exist.
        RuntimeError: If the feature names cannot be loaded.
    """
    project_root = _get_project_root()
    feature_names_path = project_root / "models" / "feature_names.pkl"

    if not feature_names_path.exists():
        raise FileNotFoundError(
            f"Feature names file not found at {feature_names_path}. Please train and save the model first."
        )

    try:
        feature_names = joblib.load(feature_names_path)
        if not isinstance(feature_names, list):
            raise ValueError("Feature names must be stored as a list.")
        return feature_names
    except Exception as error:
        raise RuntimeError(f"Failed to load feature names: {error}") from error


def predict_rating(
    category: str,
    pricing_for_2: float,
    locality: str,
    dining_review_count: float,
    delivery_rating: float,
    delivery_rating_count: float,
) -> float:
    """
    Predict a restaurant dining rating using the saved model.

    Args:
        category (str): Restaurant category.
        pricing_for_2 (float): Pricing for two people.
        locality (str): Restaurant locality.
        dining_review_count (float): Dining review count.
        delivery_rating (float): Delivery rating.
        delivery_rating_count (float): Delivery rating count.

    Returns:
        float: The predicted dining rating rounded to two decimal places.

    Raises:
        ValueError: If the category or locality is unknown to the encoder.
        RuntimeError: If prediction fails.
    """
    # Load the trained model
    model = load_model()

    # Load the saved label encoders
    label_encoders = load_label_encoders()

    # Load the saved feature names
    feature_names = load_feature_names()

    # Make sure the required feature names are available
    required_features = [
        "Category",
        "Pricing_for_2",
        "Locality",
        "Dining_Review_Count",
        "Delivery_Rating",
        "Delivery_Rating_Count",
    ]

    missing_features = [feature for feature in required_features if feature not in feature_names]

    if missing_features:
        raise ValueError(
            f"Saved feature names do not match the expected input format. Missing: {missing_features}"
        )

    # Encode the category using its LabelEncoder
    if "Category" not in label_encoders:
        raise RuntimeError("Category label encoder is missing.")

    try:
        encoded_category = label_encoders["Category"].transform([str(category)])[0]
    except ValueError as error:
        raise ValueError(
            f"Unknown category '{category}'. It was not seen during training."
        ) from error

    # Encode the locality using its LabelEncoder
    if "Locality" not in label_encoders:
        raise RuntimeError("Locality label encoder is missing.")
    try:
        encoded_locality = label_encoders["Locality"].transform([str(locality)])[0]
    except ValueError as error:
        raise ValueError(
            f"Unknown locality '{locality}'. It was not seen during training."
        ) from error

    # Create a dictionary with the model input values
    feature_values = {
        "Category": encoded_category,
        "Pricing_for_2": float(pricing_for_2),
        "Locality": encoded_locality,
        "Dining_Review_Count": float(dining_review_count),
        "Delivery_Rating": float(delivery_rating),
        "Delivery_Rating_Count": float(delivery_rating_count),
    }

    # Build a one-row DataFrame using the saved feature order
    input_df = pd.DataFrame([feature_values], columns=feature_names)

    try:
        # Predict the dining rating
        prediction = model.predict(input_df)[0]
    except Exception as error:
        raise RuntimeError(f"Prediction failed: {error}") from error

    # Return the prediction rounded to two decimal places
    return round(float(prediction), 2)