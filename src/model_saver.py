from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
from sklearn.preprocessing import LabelEncoder


def save_model(
    best_model_name: str,
    best_model: object,
    label_encoders: Dict[str, LabelEncoder],
    models_folder: str = "models",
    feature_names: Optional[List[str]] = None,
) -> Tuple[Path, Path, Path, Path]:
    """
    Save the trained model, the label encoders, feature names, and a small text summary.

    Args:
        best_model_name (str): The name of the best-performing model.
        best_model (object): The trained machine learning model.
        label_encoders (Dict[str, LabelEncoder]): A dictionary of fitted encoders.
        models_folder (str): The folder where model files will be saved.
        feature_names (Optional[List[str]]): The feature column names used during training.

    Returns:
        Tuple[Path, Path, Path, Path]: The file paths for the model, encoders,
        feature names file, and info file.
    """
    # Create a project-level path so the saved files are stored in the repository
    project_root = Path(__file__).resolve().parent.parent

    # If the user passed a relative folder name, place it inside the project root
    if Path(models_folder).is_absolute():
        models_dir = Path(models_folder)
    else:
        models_dir = project_root / models_folder

    # Create the output folder if it does not already exist
    models_dir.mkdir(parents=True, exist_ok=True)

    try:
        # Save the trained model using joblib
        model_path = models_dir / "best_model.pkl"
        joblib.dump(best_model, model_path)

        # Save all label encoders using joblib
        encoders_path = models_dir / "label_encoders.pkl"
        joblib.dump(label_encoders, encoders_path)

        # Prepare the feature names to save
        if feature_names is None:
            feature_names_to_save: List[str] = []
        else:
            feature_names_to_save = list(feature_names)

        # Save the feature names using joblib
        feature_names_path = models_dir / "feature_names.pkl"
        joblib.dump(feature_names_to_save, feature_names_path)

        # Create a text file with basic information about the saved model
        info_path = models_dir / "model_info.txt"
        save_date = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        info_content = (
            f"Best Model Name: {best_model_name}\n"
            f"Save Date: {save_date}\n"
            f"Number of Features: {len(feature_names_to_save)}\n"
            f"Number of Label Encoders: {len(label_encoders)}\n"
        )
        info_path.write_text(info_content, encoding="utf-8")

        # Print success messages for the user
        print("Model saved successfully.")
        print("Label encoders saved successfully.")
        print("Feature names saved successfully.")

        # Return the paths to the created files
        return model_path, encoders_path, feature_names_path, info_path

    except Exception as error:
        # Raise a clear error if saving fails
        raise RuntimeError(f"Failed to save model files: {error}") from error