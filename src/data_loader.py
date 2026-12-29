import pandas as pd
from pathlib import Path
from typing import Tuple


def load_datasets() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load both restaurant CSV files from the data folder.

    This function:
    1. Finds the project folder using the current file location.
    2. Loads the CSV files from the data folder.
    3. Displays useful dataset information.
    4. Returns both DataFrames.

    Returns:
        tuple: A tuple containing the Pune DataFrame and Bangalore DataFrame.
    """
    # Get the project root by going up one level from the src folder
    project_root = Path(__file__).resolve().parent.parent

    # Build the data folder path inside the project root
    data_dir = project_root / "data"

    # Define the full paths to the CSV files
    pune_file = data_dir / "Pune Restaurants.csv"
    bangalore_file = data_dir / "Bangalore_Restaurants.csv"

    # Try to read both CSV files and handle errors safely
    try:
        # Load the Pune restaurant dataset
        pune_df = pd.read_csv(pune_file)

        # Load the Bangalore restaurant dataset
        bangalore_df = pd.read_csv(bangalore_file)

    except FileNotFoundError as error:
        # Raise a clear error if the files are missing
        raise FileNotFoundError(
            f"One or more dataset files were not found. "
            f"Please check the 'data' folder. Error: {error}"
        ) from error

    except Exception as error:
        # Raise a clear error for any other loading problem
        raise RuntimeError(f"An error occurred while loading the datasets: {error}") from error

    # Define a small helper function to print dataset information
    def display_dataset_info(df: pd.DataFrame, dataset_name: str) -> None:
        # Print the dataset name
        print(f"\nDataset Name: {dataset_name}")

        # Print the number of rows
        print(f"Rows: {df.shape[0]}")

        # Print the number of columns
        print(f"Columns: {df.shape[1]}")

        # Print the column names
        print("Column Names:", list(df.columns))

        # Print the data types of each column
        print("Data Types:")
        print(df.dtypes)

        # Print the count of missing values in each column
        print("Missing Values:")
        print(df.isnull().sum())

    # Display information for the Pune dataset
    display_dataset_info(pune_df, "Pune Restaurants")

    # Display information for the Bangalore dataset
    display_dataset_info(bangalore_df, "Bangalore Restaurants")

    # Return both datasets so they can be used in later steps
    return pune_df, bangalore_df