from pathlib import Path

from src.data_loader import load_datasets
from src.data_cleaning import clean_dataset
from src.eda import perform_eda
from src.feature_engineering import prepare_features
from src.model_training import train_models
from src.model_saver import save_model


def main():
    """
    Main function to execute the complete Machine Learning pipeline.
    """

    # ==========================
    # STEP 1: Load Datasets
    # ==========================
    pune_df, bangalore_df = load_datasets()

    # ==========================
    # STEP 2: Clean Datasets
    # ==========================
    cleaned_pune_df = clean_dataset(
        pune_df,
        "Pune Restaurants"
    )

    cleaned_bangalore_df = clean_dataset(
        bangalore_df,
        "Bangalore Restaurants"
    )

    # ==========================
    # STEP 3: Create Outputs Folder
    # ==========================
    project_root = Path(__file__).resolve().parent
    outputs_dir = project_root / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)

    # ==========================
    # STEP 4: Save Cleaned Data
    # ==========================
    cleaned_pune_df.to_csv(
        outputs_dir / "cleaned_pune_restaurants.csv",
        index=False
    )

    cleaned_bangalore_df.to_csv(
        outputs_dir / "cleaned_bangalore_restaurants.csv",
        index=False
    )

    # ==========================
    # STEP 5: Exploratory Data Analysis
    # ==========================
    perform_eda(
        cleaned_pune_df,
        "Pune Restaurants",
        outputs_dir
    )

    perform_eda(
        cleaned_bangalore_df,
        "Bangalore Restaurants",
        outputs_dir
    )

    # ==========================
    # STEP 6: Feature Engineering
    # ==========================
    (
        X_train,
        X_test,
        y_train,
        y_test,
        label_encoders,
        feature_names,
    ) = prepare_features(cleaned_pune_df)

    # ==========================
    # STEP 7: Train ML Models
    # ==========================
    best_model, results = train_models(
        X_train,
        X_test,
        y_train,
        y_test,
    )

    # Find the best model name
    best_model_name = max(
        results,
        key=lambda model: results[model]["r2"]
    )

    # ==========================
    # STEP 8: Save Model
    # ==========================
    save_model(
        best_model_name,
        best_model,
        label_encoders,
        feature_names=feature_names,
    )

    # ==========================
    # FINAL MESSAGE
    # ==========================
    print("\n" + "=" * 60)
    print("PROJECT COMPLETED SUCCESSFULLY")
    print("=" * 60)


if __name__ == "__main__":
    main()