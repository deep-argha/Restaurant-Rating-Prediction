from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def perform_eda(df, dataset_name, output_folder):
    """
    Perform Exploratory Data Analysis (EDA) on the dataset.

    Parameters:
        df (pd.DataFrame): Cleaned dataset.
        dataset_name (str): Name of the dataset.
        output_folder (str or Path): Folder where figures will be saved.
    """

    # Create figures folder
    output_folder = Path(output_folder)
    figures_folder = output_folder / "figures"
    figures_folder.mkdir(parents=True, exist_ok=True)

    print(f"\n{'=' * 60}")
    print(f"EDA FOR: {dataset_name}")
    print(f"{'=' * 60}")

    # Basic information
    print(f"Rows: {df.shape[0]}")
    print(f"Columns: {df.shape[1]}")

    print("\nSummary Statistics:\n")
    print(df.describe(include="all"))

    # -----------------------------
    # Histogram - Dining Rating
    # -----------------------------
    if "Dining_Rating" in df.columns:
        plt.figure(figsize=(8, 5))
        plt.hist(df["Dining_Rating"], bins=15, edgecolor="black")
        plt.title(f"{dataset_name} - Dining Rating Distribution")
        plt.xlabel("Dining Rating")
        plt.ylabel("Frequency")
        plt.tight_layout()

        plt.savefig(
            figures_folder
            / f"{dataset_name.lower().replace(' ', '_')}_dining_rating_hist.png"
        )
        plt.close()

    # -----------------------------
    # Histogram - Pricing
    # -----------------------------
    if "Pricing_for_2" in df.columns:
        plt.figure(figsize=(8, 5))
        plt.hist(df["Pricing_for_2"], bins=15, edgecolor="black")
        plt.title(f"{dataset_name} - Pricing Distribution")
        plt.xlabel("Pricing for 2")
        plt.ylabel("Frequency")
        plt.tight_layout()

        plt.savefig(
            figures_folder
            / f"{dataset_name.lower().replace(' ', '_')}_pricing_hist.png"
        )
        plt.close()

    # -----------------------------
    # Top Categories
    # -----------------------------
    if "Category" in df.columns:
        plt.figure(figsize=(12, 6))

        (
            df["Category"]
            .value_counts()
            .head(10)
            .plot(kind="bar")
        )

        plt.title(f"{dataset_name} - Top 10 Categories")
        plt.xlabel("Category")
        plt.ylabel("Count")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()

        plt.savefig(
            figures_folder
            / f"{dataset_name.lower().replace(' ', '_')}_top_categories.png"
        )
        plt.close()

    # -----------------------------
    # Top Localities
    # -----------------------------
    if "Locality" in df.columns:
        plt.figure(figsize=(12, 6))

        (
            df["Locality"]
            .value_counts()
            .head(10)
            .plot(kind="bar")
        )

        plt.title(f"{dataset_name} - Top 10 Localities")
        plt.xlabel("Locality")
        plt.ylabel("Count")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()

        plt.savefig(
            figures_folder
            / f"{dataset_name.lower().replace(' ', '_')}_top_localities.png"
        )
        plt.close()

    # -----------------------------
    # Correlation Heatmap
    # -----------------------------
    numeric_df = df.select_dtypes(include=["number"])

    if numeric_df.shape[1] > 1:
        correlation = numeric_df.corr()

        plt.figure(figsize=(8, 6))

        plt.imshow(correlation, cmap="coolwarm")

        plt.colorbar()

        plt.xticks(
            range(len(correlation.columns)),
            correlation.columns,
            rotation=45,
            ha="right",
        )

        plt.yticks(
            range(len(correlation.columns)),
            correlation.columns,
        )

        plt.title(f"{dataset_name} - Correlation Heatmap")

        plt.tight_layout()

        plt.savefig(
            figures_folder
            / f"{dataset_name.lower().replace(' ', '_')}_correlation_heatmap.png"
        )

        plt.close()

    print("\nEDA completed successfully.")
    print(f"Charts saved inside: {figures_folder}")