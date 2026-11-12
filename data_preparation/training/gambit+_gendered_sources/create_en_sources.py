import pandas as pd

PATH = r"C:\Users\PGR0107O\OneDrive - AholdDelhaize.com\Desktop\project\data\train_data\Gambit+\baseline_scores\gambit_all_sources_all_targets_cometkiwi.parquet"

df = pd.read_parquet(PATH)

print("Columns in df:", df.columns.tolist())

en_unique = (
    df.loc[df["lang_pair"].str.startswith("en-")]
    .drop_duplicates(subset="source")
    .reset_index(drop=True)
)

print("Columns in en_unique:", en_unique.columns.tolist())
print("Unique English sources:", len(en_unique))
print(en_unique.head())

en_unique.to_parquet("gambit_plus_en_sources.parquet", index=False)