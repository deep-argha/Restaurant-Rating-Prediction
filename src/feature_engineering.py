import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from typing import Dict, List, Tuple


def prepare_features(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, Dict[str, LabelEncoder], List[str]]:
    """
    Prepare the restaurant dataset for machine learning.

    This function:
    1. Removes columns that are not useful for prediction.
    2. Removes rows where the target variable is missing.
    3. Separates features (X) and target (y).
    4. Encodes categorical features using LabelEncoder.
    5. Splits the data into training and testing sets.

    Args:
        df (pd.DataFrame): The cleaned restaurant dataset.

    Returns:
        tuple: A tuple containing X_train, X_test, y_train, y_test, label_encoders, and feature_names.
    """
    # Check whether the input is a pandas DataFrame
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    # Create a working copy so the original data remains safe
    working_df = df.copy()

    # Define the columns that should not be used for prediction
    columns_to_drop = [
        "Restaurant_Name",
        "Website",
        "Address",
        "Phone_No",
        "Latitude",
        "Longitude",
        "Known_for1",
        "Known_for2",
    ]

    # Remove only the columns that actually exist in the dataset
    existing_columns = [col for col in columns_to_drop if col in working_df.columns]
    if existing_columns:
        working_df = working_df.drop(columns=existing_columns)

    # Define the target variable
    target_column = "Dining_Rating"

    # Make sure the target column exists
    if target_column not in working_df.columns:
        raise ValueError(f"Target column '{target_column}' was not found in the dataset.")

    # Print the original size of the dataset before removing missing target values
    print(f"Original Shape: {working_df.shape}")

    # Remove rows where the target variable has missing values
    working_df = working_df.dropna(subset=[target_column]).reset_index(drop=True)

    # Separate the features and the target
    X = working_df.drop(columns=[target_column])
    y = working_df[target_column]

    # Store the feature names before encoding
    feature_names = list(X.columns)

    # Print the shape of the features and target after cleaning
    print(f"Features Shape: {X.shape}")
    print(f"Target Shape: {y.shape}")

    # Automatically find categorical columns
    categorical_columns = X.select_dtypes(include=["object", "category"]).columns.tolist()

    # Create a dictionary to store all LabelEncoders
    label_encoders: Dict[str, LabelEncoder] = {}

    # Apply LabelEncoder to each categorical column
    for column in categorical_columns:
        # Create a new encoder for this column
        encoder = LabelEncoder()

        # Convert the column to string values to avoid any type issues
        X[column] = encoder.fit_transform(X[column].astype(str))

        # Store the encoder in the dictionary
        label_encoders[column] = encoder

    # Split the data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
    )

    # Print information about the split
    print(f"Training Samples: {X_train.shape[0]}")
    print(f"Testing Samples: {X_test.shape[0]}")
    print(f"Categorical Columns Encoded: {categorical_columns}")

    # Return the prepared training and testing data plus the feature names
    return X_train, X_test, y_train, y_test, label_encoders, feature_names