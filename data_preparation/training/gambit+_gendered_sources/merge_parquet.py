from pathlib import Path
import pandas as pd


# ============================================================
# Paths
# ============================================================

INPUT_DIR = Path(
    r"C:\Users\PGR0107O\OneDrive - AholdDelhaize.com\Desktop\project\data\train_data\Gambit+\gendered_scores"
)

OUTPUT_FILE = INPUT_DIR / (
    "gambit_plus_gendered_all_sources_all_targets_cometkiwi.parquet"
)


# ============================================================
# Merge parquet files
# ============================================================

def merge_parquet_files():

    parquet_files = sorted(
        file for file in INPUT_DIR.glob("*.parquet")
        if file != OUTPUT_FILE
    )

    if not parquet_files:
        raise FileNotFoundError("No parquet files found.")

    dataframes = []

    for file in parquet_files:

        df = pd.read_parquet(file)

        print(f"Reading: {file.name} | Rows: {len(df):,}")

        dataframes.append(df)

    merged_df = pd.concat(dataframes, ignore_index=True)

    merged_df.to_parquet(OUTPUT_FILE, index=False)

    print("\nMerge completed successfully!")
    print(f"Total files: {len(parquet_files)}")
    print(f"Total rows: {len(merged_df):,}")
    print(f"Total columns: {len(merged_df.columns)}")
    print(f"Duplicate rows: {merged_df.duplicated().sum():,}")
    print(f"Output: {OUTPUT_FILE}")


if __name__ == "__main__":
    merge_parquet_files()