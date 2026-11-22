from pathlib import Path
import pandas as pd

# 1. File paths
CSV_DIR = Path(r"C:\Users\PGR0107O\OneDrive - AholdDelhaize.com\Desktop\project\data\train_data\generated")
PARQUET_PATH = Path(r"C:\Users\PGR0107O\OneDrive - AholdDelhaize.com\Desktop\project\data\train_data\Gambit+\baseline_scores\gambit_all_sources_all_targets_cometkiwi.parquet")
# Άλλαξα ελαφρώς το όνομα για να ξέρεις ότι περιέχει τα πάντα
OUTPUT_CSV = Path(r"combined_en_el_all_gendered_vol2.csv")

# 2. Διαβάζουμε όλα τα *gendered.csv (κρατάμε ΟΛΕΣ τις γραμμές και ΟΛΕΣ τις στήλες)
csv_files = sorted(
    f for f in CSV_DIR.glob("*rewritten.csv")
    if f.resolve() != OUTPUT_CSV.resolve()
)

all_dfs = []
for file_path in csv_files:
    # Διαβάζουμε το αρχείο ακριβώς όπως είναι
    df = pd.read_csv(file_path, dtype=str, keep_default_na=False)
    all_dfs.append(df)

if not all_dfs:
    raise FileNotFoundError("No '*rewritten.csv' files found in the specified directory.")

# Ενώνουμε όλα τα CSV
df_csv = pd.concat(all_dfs, ignore_index=True)
df_csv["id"] = df_csv["id"].astype(str).str.strip()

# 3. Read the Parquet file and filter for lang_pair == "en-el"
df_pq = pd.read_parquet(PARQUET_PATH)
df_pq_el = df_pq[df_pq["lang_pair"].astype(str).str.strip() == "en-el"][["id", "masc", "fem"]].copy()
df_pq_el["id"] = df_pq_el["id"].astype(str).str.strip()
df_pq_el = df_pq_el.drop_duplicates(subset=["id"])

# 4. Merge on 'id' to append 'masc' and 'fem' columns
final_df = pd.merge(df_csv, df_pq_el, on="id", how="left")

# 5. Export the merged dataset to CSV
final_df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")

matched = final_df["masc"].notna().sum()
print(f"CSV files processed: {len(csv_files)}")
print(f"Total rows (ALL rows): {len(final_df)}")
print(f"Matched with 'en-el' in Parquet: {matched} / {len(final_df)}")
print(f"Output columns: {final_df.columns.tolist()}")
print(f"Saved CSV to: {OUTPUT_CSV.resolve()}")