"""
Ενώνει όλα τα *rewritten.csv σε ένα CSV, κρατώντας ΜΟΝΟ τις γραμμές με changed=true,
και για κάθε id προσθέτει τις 2 ελληνικές μεταφράσεις (masc, fem) από το parquet (lang_pair = en-el).

Είσοδοι:
    train_data/gendered_sentences_en-el/*rewritten.csv
    train_data/Gambit+/baseline_scores/gambit_all_sources_all_targets_cometkiwi.parquet

Έξοδος:
    train_data/gendered_sentences_en-el/changed_true_en_el_with_translations.csv
"""
from pathlib import Path
import pandas as pd

# ───────────────────────── Ρυθμίσεις ─────────────────────────
TRAIN_DATA_DIR = Path(r"C:\Users\PGR0107O\OneDrive - AholdDelhaize.com\Desktop\project\data\train_data")

CSV_DIR = TRAIN_DATA_DIR / "gendered_sentences_en-el"
CSV_GLOB = "*rewritten.csv"
PARQUET_PATH = TRAIN_DATA_DIR / "Gambit+" / "baseline_scores" / "gambit_all_sources_all_targets_cometkiwi.parquet"
TARGET_LP = "en-el"

OUTPUT_CSV = CSV_DIR / "changed_true_en_el_with_translations.csv"

# ───────────────────────── 1. Όλα τα CSV σε ένα ─────────────────────────
csv_files = sorted(CSV_DIR.glob(CSV_GLOB))
if not csv_files:
    raise FileNotFoundError(f"Δεν βρέθηκαν αρχεία '{CSV_GLOB}' στο {CSV_DIR}")

df_csv = pd.concat(
    (pd.read_csv(f, dtype=str, keep_default_na=False) for f in csv_files),
    ignore_index=True,
)
df_csv["id"] = df_csv["id"].astype(str).str.strip()
n_all = len(df_csv)

# Κρατάμε μόνο τις γραμμές με changed=true
df_csv = df_csv[df_csv["changed"].astype(str).str.strip().str.lower() == "true"].reset_index(drop=True)

# Αν κάποιο CSV έχει ήδη masc/fem, τα πετάμε ώστε να μπουν τα σωστά από το parquet
df_csv = df_csv.drop(columns=[c for c in ("masc", "fem") if c in df_csv.columns])

# ───────────────────────── 2. Ελληνικές μεταφράσεις από το parquet ─────────────────────────
pq = pd.read_parquet(PARQUET_PATH, columns=["id", "lang_pair", "masc", "fem"])
pq = pq[pq["lang_pair"].astype(str).str.strip() == TARGET_LP][["id", "masc", "fem"]].copy()
pq["id"] = pq["id"].astype(str).str.strip()
pq = pq.drop_duplicates(subset="id")

# ───────────────────────── 3. Merge ανά id ─────────────────────────
final = df_csv.merge(pq, on="id", how="left")

# ───────────────────────── 4. Αποθήκευση ─────────────────────────
# utf-8-sig ώστε να ανοίγουν σωστά τα ελληνικά και στο Excel
final.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")

missing = final.loc[final["masc"].isna(), "id"].unique().tolist()
print(f"CSV αρχεία:                {len(csv_files)}")
print(f"Γραμμές σε όλα τα CSV:     {n_all}")
print(f"Με changed=true (κρατήθηκαν): {len(final)}")
print(f"Βρέθηκαν masc/fem:         {final['masc'].notna().sum()} / {len(final)}")
if missing:
    print(f"[!] id χωρίς μετάφραση:    {len(missing)}  (π.χ. {missing[:10]})")
print(f"Στήλες:                    {final.columns.tolist()}")
print(f"Αποθηκεύτηκε:              {OUTPUT_CSV}")
