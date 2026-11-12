import pandas as pd
from pathlib import Path
from datasets import load_dataset

PATH = r"C:\Users\PGR0107O\OneDrive - AholdDelhaize.com\Desktop\project\data\train_data\Gambit+\baseline_scores\gambit_all_sources_all_targets_cometkiwi.parquet"
PATTERN = r"\b(?:they|them|their|theirs|themselves|themself)\b"

gp = pd.read_parquet(PATH)
df = (
    gp[gp["lang_pair"].str.startswith("en-")]
    .drop_duplicates("source")[["id", "source", "meta_doc_id"]]
    .reset_index(drop=True)
)

mask = df["source"].str.contains(PATTERN, case=False, na=False, regex=True)
neutral = df[mask].reset_index(drop=True)

g = load_dataset("ailsntua/GAMBIT", split="train").to_pandas()
rows = g.iloc[neutral["meta_doc_id"].astype(int)].reset_index(drop=True)

neutral["ISCO_ID"] = rows["ISCO_ID"]
neutral["ISCO_NAME"] = rows["ISCO_NAME"]

print("Με they/them/their:", len(neutral))
neutral.to_parquet("gambit_plus_en_neutral.parquet", index=False)

ex = neutral.sample(1).iloc[0]
print("\n--- Παράδειγμα ---")
print("id:         ", ex["id"])
print("ISCO_ID:    ", ex["ISCO_ID"])
print("ISCO_NAME:  ", ex["ISCO_NAME"])
print("SOURCE:     ", ex["source"])

CHUNK_SIZE = 100
OUT_DIR = Path("neutral_chunks")
OUT_DIR.mkdir(exist_ok=True)

out = neutral[["id", "source", "ISCO_NAME"]]

n_files = 0
for start in range(0, len(out), CHUNK_SIZE):
    n_files += 1
    chunk = out.iloc[start:start + CHUNK_SIZE]
    chunk.to_csv(
        OUT_DIR / f"gambit_plus_en_neutral_{n_files:03d}.csv",
        index=False,
        encoding="utf-8-sig",
    )

print(f"\n{n_files} saved CSV in the folder {OUT_DIR.resolve()}")