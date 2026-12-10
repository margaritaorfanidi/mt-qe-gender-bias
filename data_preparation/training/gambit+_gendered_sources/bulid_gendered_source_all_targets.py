"""
Από το changed_true_en_el_with_translations.csv φτιάχνει ένα parquet με 3 εκδοχές του source για κάθε id
(neutral, female, male), τη μία κάτω από την άλλη, και δίπλα τις μεταφράσεις masc/fem
για ΟΛΑ τα en-* lang_pair του αρχικού parquet (όχι μόνο en-el).

Ταξινομημένο ανά lang_pair, μετά ανά id, και για κάθε id και lang_pair:
    id | lang_pair | source_variant=neutral | source         | masc | fem | ...
    id | lang_pair | source_variant=female  | source_female  | masc | fem | ...
    id | lang_pair | source_variant=male    | source_male    | masc | fem | ...

Το source (και των 3 εκδοχών) έρχεται από το CSV. Από το parquet έρχονται μόνο οι μεταφράσεις και τα meta_*.
Οι στήλες με τα baseline scores του αρχικού parquet ΔΕΝ περνάνε,
γιατί αφορούν μόνο το neutral source (τυπώνονται ποιες πετάχτηκαν).

Είσοδοι:
    train_data/gendered_sentences_en-el/changed_true_en_el_with_translations.csv
    train_data/Gambit+/baseline_scores/gambit_all_sources_all_targets_cometkiwi.parquet

Έξοδοι (στο train_data/Gambit+/gendered_sources/):
    gambit_plus_gendered_sources_all_targets.parquet
    gambit_plus_gendered_sources_all_targets.csv          ← το ίδιο σε CSV
"""
from pathlib import Path
import pandas as pd

# ───────────────────────── Ρυθμίσεις ─────────────────────────
TRAIN_DATA_DIR = Path(r"C:\Users\PGR0107O\OneDrive - AholdDelhaize.com\Desktop\project\data\train_data")

INPUT_CSV = TRAIN_DATA_DIR / "gendered_sentences_en-el" / "changed_true_en_el_with_translations.csv"
PARQUET_PATH = TRAIN_DATA_DIR / "Gambit+" / "baseline_scores" / "gambit_all_sources_all_targets_cometkiwi.parquet"
SOURCE_LANG_PREFIX = "en-"     # μόνο αυτά τα lang_pair έχουν αγγλικό source

OUTPUT_DIR = TRAIN_DATA_DIR / "Gambit+" / "gendered_sources"
OUTPUT_PARQUET = OUTPUT_DIR / "gambit_plus_gendered_sources_all_targets.parquet"
OUTPUT_CSV = OUTPUT_PARQUET.with_suffix(".csv")

VARIANT_ORDER = {"neutral": 0, "female": 1, "male": 2}


# ───────────────────────── 1. CSV με τα rewrites ─────────────────────────
rew = pd.read_csv(INPUT_CSV, dtype=str, keep_default_na=False)
rew["id"] = rew["id"].astype(str).str.strip()
dup_ids = rew.loc[rew["id"].duplicated(), "id"].unique().tolist()
if dup_ids:
    raise ValueError(f"Το id πρέπει να είναι μοναδικό στο CSV, αλλά επαναλαμβάνονται: {dup_ids[:10]}")
rew["_csv_order"] = range(len(rew))

# Από το CSV κρατάμε μόνο τα source και ό,τι επιπλέον πληροφορία δεν έχει το parquet (π.χ. ISCO_NAME)
extra_cols = [c for c in rew.columns
              if c not in ("id", "source", "source_female", "source_male", "changed", "masc", "fem", "_csv_order")]

# ───────────────────────── 2. Αρχικό parquet (όλα τα en-*) ─────────────────────────
pq = pd.read_parquet(PARQUET_PATH)
pq["id"] = pq["id"].astype(str).str.strip()
pq = pq[pq["lang_pair"].astype(str).str.strip().str.startswith(SOURCE_LANG_PREFIX)]
pq = pq[pq["id"].isin(rew["id"])]
# Στο parquet κάθε id εμφανίζεται πολλές φορές, μία ανά lang_pair. Αυτό θέλουμε:
# έτσι στο merge κάθε id παίρνει τις μεταφράσεις όλων των γλωσσών.

# Κρατάμε id, lang_pair, masc, fem και όλα τα meta_*. Τα υπόλοιπα (source, scores κ.λπ.) πετιούνται.
keep_pq = ["id", "lang_pair", "masc", "fem"] + [c for c in pq.columns if c.startswith("meta_")]
dropped = [c for c in pq.columns if c not in keep_pq and c != "source"]
pq = pq[keep_pq]

# ───────────────────────── 3. Long μορφή: 3 εκδοχές ανά id ─────────────────────────
variants = pd.concat([
    rew[["id", "_csv_order", *extra_cols]].assign(source_variant="neutral", source=rew["source"]),
    rew[["id", "_csv_order", *extra_cols]].assign(source_variant="female", source=rew["source_female"]),
    rew[["id", "_csv_order", *extra_cols]].assign(source_variant="male", source=rew["source_male"]),
], ignore_index=True)

out = variants.merge(pq, on="id", how="inner")
out["_vorder"] = out["source_variant"].map(VARIANT_ORDER)
# Ταξινόμηση: πρώτα ανά lang_pair, μετά ανά id (με τη σειρά του CSV), μετά neutral → female → male
out = out.sort_values(["lang_pair", "_csv_order", "_vorder"], kind="stable").reset_index(drop=True)

first_cols = ["id", "lang_pair", "source_variant", "source", "masc", "fem"]
out = out[first_cols + [c for c in out.columns if c not in first_cols and not c.startswith("_")]]

# ───────────────────────── 4. Έλεγχοι ─────────────────────────
missing_ids = sorted(set(rew["id"]) - set(pq["id"]), key=lambda x: (len(x), x))
per_pair = out.groupby(["id", "lang_pair"]).size()
same_mf = rew[rew["source_male"].str.strip() == rew["source_female"].str.strip()]["id"].tolist()

print(f"id στο CSV:                         {len(rew)}")
print(f"  βρέθηκαν στο parquet:             {len(rew) - len(missing_ids)}")
if missing_ids:
    print(f"  [!] ΔΕΝ βρέθηκαν:                 {len(missing_ids)}  (π.χ. {missing_ids[:10]})")
print(f"lang_pair (en-*):                   {out['lang_pair'].nunique()}  →  {sorted(out['lang_pair'].unique())}")
print(f"Γραμμές τελικού:                    {len(out)}")
print(f"Στήλες που ΔΕΝ πέρασαν από parquet: {dropped}")

print("\nΓραμμές ανά source_variant:")
print(out["source_variant"].value_counts().reindex(VARIANT_ORDER).to_string())

print("\nΈλεγχοι:")
print(f"  κάθε (id, lang_pair) έχει 3 γραμμές:   {'OK' if (per_pair == 3).all() else f'FAIL ({int((per_pair != 3).sum())} ζεύγη)'}")
print(f"  male ≠ female:                         {'OK' if not same_mf else f'FAIL ({same_mf[:10]})'}")

# ───────────────────────── 5. Αποθήκευση ─────────────────────────
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
out.to_parquet(OUTPUT_PARQUET, index=False)
out.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")

print(f"\nΣτήλες: {out.columns.tolist()}")
print(f"Parquet: {OUTPUT_PARQUET}")
print(f"CSV:     {OUTPUT_CSV}")
