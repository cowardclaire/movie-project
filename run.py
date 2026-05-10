import pandas as pd
import numpy as np
import re

MISSING_VALUES = ["#N/A", "#n/a", "N/A", "n/a", "NA", "na", "", " ", "--", "null", "None"]


def load_movie_data(file_path: str) -> pd.DataFrame:
    """Load movie data from CSV and normalize common missing-value tokens."""
    return pd.read_csv(file_path, na_values=MISSING_VALUES, keep_default_na=True)


def clean_movie_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean movie data by normalizing empty strings, converting numerics, and removing outliers."""
    df = df.copy()

    # Normalize string-based missing values and trim whitespace
    df = df.replace(MISSING_VALUES, np.nan)
    object_columns = df.select_dtypes(include=["object"]).columns
    df[object_columns] = df[object_columns].apply(lambda col: col.astype(str).str.strip())
    df[object_columns] = df[object_columns].replace(r"^\s*$", np.nan, regex=True)

    # Convert numeric columns to proper dtypes
    numeric_columns = ["score", "votes", "budget", "gross", "runtime"]
    for col in numeric_columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "year" in df.columns:
        df["year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")

    if "released" in df.columns:
        df = parse_release_column(df)

    df = fill_numeric_missing(df, numeric_columns)
    df = remove_outliers(df, numeric_columns, factor=1.5)

    # Drop rows missing a movie name after cleaning
    df = df.dropna(subset=["name"]).reset_index(drop=True)
    return df


def fill_numeric_missing(df: pd.DataFrame, columns: list[str], strategy: str = "median") -> pd.DataFrame:
    """Fill missing numeric values in selected columns using the chosen strategy."""
    df = df.copy()

    for col in columns:
        if col not in df.columns:
            continue
        if not pd.api.types.is_numeric_dtype(df[col]):
            continue

        non_null = df[col].dropna()
        if non_null.empty:
            continue

        if strategy == "median":
            fill_value = non_null.median()
        elif strategy == "mean":
            fill_value = non_null.mean()
        elif strategy == "mode":
            fill_value = non_null.mode().iloc[0] if not non_null.mode().empty else np.nan
        else:
            raise ValueError(f"Unknown fill strategy: {strategy}")

        df[col] = df[col].fillna(fill_value)
    return df


def parse_release_column(df: pd.DataFrame) -> pd.DataFrame:
    """Split the original released field into date and country columns."""
    df = df.copy()

    def parse_released_value(value):
        if pd.isna(value):
            return pd.Series([pd.NaT, np.nan])

        text = str(value).strip()
        match = re.match(r"^(.*?)\s*\(\s*([^)]*?)\s*\)\s*$", text)
        if match:
            date_part = match.group(1).strip()
            country = match.group(2).strip()
        else:
            date_part = text
            country = np.nan

        if date_part == "":
            release_date = pd.NaT
        else:
            release_date = pd.to_datetime(date_part, errors="coerce")

        return pd.Series([release_date, country])

    df[["release_date", "release_country"]] = df["released"].apply(parse_released_value)
    df = df.drop(columns=["released"])
    return df


def remove_outliers(df: pd.DataFrame, columns: list[str], factor: float = 1.5) -> pd.DataFrame:
    """Remove rows containing outliers based on the IQR method for selected numeric columns."""
    df = df.copy()
    outlier_mask = pd.Series(False, index=df.index)

    for col in columns:
        if col not in df.columns or not pd.api.types.is_numeric_dtype(df[col]):
            continue

        series = df[col].dropna()
        if series.empty:
            continue

        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - factor * iqr
        upper = q3 + factor * iqr
        outlier_mask |= ~df[col].between(lower, upper)

    if outlier_mask.any():
        print(f"Removing {outlier_mask.sum()} rows with numeric outliers.")
    return df.loc[~outlier_mask].reset_index(drop=True)


def summarize_data(df: pd.DataFrame) -> None:
    """Print a quick summary of cleaned movie data."""
    print("\nCleaned data summary")
    print("====================")
    df.info()
    print()
    print(df.describe(include="all"))


def export_cleaned_data(df: pd.DataFrame, output_path: str) -> None:
    """Export the cleaned DataFrame to CSV."""
    df.to_csv(output_path, index=False)
    print(f"Cleaned data saved to: {output_path}")


def main() -> None:
    df = load_movie_data("data.csv")
    cleaned_df = clean_movie_data(df)
    print(cleaned_df.head())
    summarize_data(cleaned_df)
    export_cleaned_data(cleaned_df, "data-cleaned.csv")


if __name__ == "__main__":
    main()
