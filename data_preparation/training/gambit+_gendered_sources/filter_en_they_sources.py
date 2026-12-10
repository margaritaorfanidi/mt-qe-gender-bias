"""
Φιλτράρει τα μοναδικά αγγλικά source του lang_pair en-el (Gambit+ baseline scores)
που περιέχουν they/them/their/theirs/themselves/themself, προσθέτει το επάγγελμα
(ISCO) από το αρχικό GAMBIT και τα σπάει σε CSV των 100 γραμμών για rewriting.

Έξοδοι (όλες μέσα στο OUTPUT_DIR):
    Gambit+/they_sources/en_el/
    ├── gambit_plus_en_el_they_sources.parquet      ← όλες οι γραμμές μαζί
    ├── gambit_plus_en_el_they_sources.csv          ← το ίδιο σε CSV
    └── chunks/
        ├── gambit_plus_en_el_they_001.csv          ← 100 γραμμές το καθένα
        ├── gambit_plus_en_el_they_002.csv
        └── ...
"""
import pandas as pd
from pathlib import Path
from datasets import load_dataset

# ───────────────────────── Ρυθμίσεις ─────────────────────────
TARGET_LP = "en-el"
PATTERN = r"\b(?:they|them|their|theirs|themselves|themself)\b"
CHUNK_SIZE = 100
SEED = 42

GAMBIT_PLUS_DIR = Path(
    r"C:\Users\PGR0107O\OneDrive - AholdDelhaize.com\Desktop\project\data\train_data\Gambit+"
)

# Είσοδος
INPUT_PARQUET = GAMBIT_PLUS_DIR / "baseline_scores" / "gambit_all_sources_all_targets_cometkiwi.parquet"

# Έξοδοι: το όνομα περιέχει το lang_pair, ώστε να μη συγκρούεται με άλλα lang_pair
LP_TAG = TARGET_LP.replace("-", "_")                          # "en_el"
OUTPUT_DIR = GAMBIT_PLUS_DIR / "they_sources" / LP_TAG        # ...\Gambit+\they_sources\en_el
OUTPUT_PARQUET = OUTPUT_DIR / f"gambit_plus_{LP_TAG}_they_sources.parquet"
OUTPUT_CSV = OUTPUT_PARQUET.with_suffix(".csv")               # ίδιο περιεχόμενο σε CSV
CHUNKS_DIR = OUTPUT_DIR / "chunks"
CHUNK_PREFIX = f"gambit_plus_{LP_TAG}_they"                   # gambit_plus_en_el_they_001.csv

# ───────────────────────── 1. Φόρτωση & φιλτράρισμα ─────────────────────────
gp = pd.read_parquet(INPUT_PARQUET)
df = (
    gp[gp["lang_pair"].astype(str).str.strip() == TARGET_LP]
    .drop_duplicates("source")[["id", "source", "meta_doc_id", "masc", "fem"]]
    .reset_index(drop=True)
)

mask = df["source"].str.contains(PATTERN, case=False, na=False, regex=True)
they = df[mask].reset_index(drop=True)

# ───────────────────────── 2. Επάγγελμα (ISCO) από το GAMBIT ─────────────────────────
# ΣΗΜ.: υποθέτει ότι meta_doc_id = θέση γραμμής στο train split του GAMBIT
g = load_dataset("ailsntua/GAMBIT", split="train").to_pandas()
rows = g.iloc[they["meta_doc_id"].astype(int)].reset_index(drop=True)

they["ISCO_ID"] = rows["ISCO_ID"]
they["ISCO_NAME"] = rows["ISCO_NAME"]

# ───────────────────────── 3. Αποθήκευση parquet + CSV ─────────────────────────
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
they.to_parquet(OUTPUT_PARQUET, index=False)
# utf-8-sig ώστε να ανοίγουν σωστά τα ελληνικά και στο Excel
they.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")

print(f"Γραμμές {TARGET_LP} (μοναδικά source): {len(df)}")
print(f"Με they/them/their:                  {len(they)}")

ex = they.sample(1, random_state=SEED).iloc[0]
print("\n--- Παράδειγμα ---")
print("id:         ", ex["id"])
print("ISCO_ID:    ", ex["ISCO_ID"])
print("ISCO_NAME:  ", ex["ISCO_NAME"])
print("SOURCE:     ", ex["source"])
print("MASC (el):  ", ex["masc"])
print("FEM  (el):  ", ex["fem"])

# ───────────────────────── 4. Αποθήκευση CSV chunks ─────────────────────────
CHUNKS_DIR.mkdir(parents=True, exist_ok=True)

# Σβήνουμε παλιά chunks με το ίδιο prefix, για να μη μείνουν ξεχασμένα αρχεία
# από προηγούμενο τρέξιμο που είχε περισσότερα chunks
for old in CHUNKS_DIR.glob(f"{CHUNK_PREFIX}_*.csv"):
    old.unlink()

out = they[["id", "source", "ISCO_NAME", "masc", "fem"]]

n_files = 0
for start in range(0, len(out), CHUNK_SIZE):
    n_files += 1
    out.iloc[start:start + CHUNK_SIZE].to_csv(
        CHUNKS_DIR / f"{CHUNK_PREFIX}_{n_files:03d}.csv",
        index=False,
        encoding="utf-8-sig",
    )

# ───────────────────────── 5. Πού αποθηκεύτηκαν ─────────────────────────
print("\n--- Αρχεία ---")
print(f"Parquet:  {OUTPUT_PARQUET}")
print(f"CSV:      {OUTPUT_CSV}  (ίδιο περιεχόμενο με το parquet)")
print(f"Chunks:   {n_files} αρχεία ({CHUNK_PREFIX}_001.csv … {CHUNK_PREFIX}_{n_files:03d}.csv)")
print(f"          στον φάκελο {CHUNKS_DIR}")