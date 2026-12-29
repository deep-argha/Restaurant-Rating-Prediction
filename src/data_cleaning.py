import pandas as pd


def clean_dataset(df, dataset_name):
    """
    Clean a restaurant dataset by removing duplicate rows and handling missing values.

    Args:
        df (pd.DataFrame): The raw dataset that needs cleaning.
        dataset_name (str): The name of the dataset for printing.

    Returns:
        pd.DataFrame: The cleaned dataset.
    """
    # Print a heading so the output is easy to read
    print(f"\nCleaning dataset: {dataset_name}")

    # Show the size of the dataset before cleaning
    print(f"Original Shape: {df.shape}")

    # Count how many duplicate rows are present
    duplicate_rows = df.duplicated().sum()
    print(f"Duplicate Rows: {duplicate_rows}")

    # Show missing values before cleaning starts
    print("Missing Values Before Cleaning:")
    print(df.isnull().sum())

    # Remove duplicate rows from the DataFrame
    df = df.drop_duplicates().reset_index(drop=True)

    # Go through each column and fill missing values properly
    for column in df.columns:
        # Check if the column contains numeric data
        if pd.api.types.is_numeric_dtype(df[column]):
            # Fill missing numeric values with the median of that column
            median_value = df[column].median()
            df[column] = df[column].fillna(median_value)
        else:
            # Fill missing text values with a simple placeholder
            df[column] = df[column].fillna("Unknown")

    # Show missing values after cleaning
    print("Missing Values After Cleaning:")
    print(df.isnull().sum())

    # Show the final shape of the cleaned dataset
    print(f"Final Shape: {df.shape}")

    # Return the cleaned DataFrame
    return df