from pathlib import Path
import sys
import textwrap
import pandas as pd

# 1. File path
PARQUET_PATH = Path(r"C:\Users\PGR0107O\OneDrive - AholdDelhaize.com\Desktop\project\data\train_data\Gambit+\baseline_scores\gambit_all_sources_all_targets_cometkiwi.parquet")
LANG_PAIR = "en-el"
WRAP_WIDTH = 110  # σπάει τις γραμμές για ευανάγνωστη εμφάνιση (το κείμενο τυπώνεται ολόκληρο)

# Πιθανά ονόματα για τη στήλη του source κειμένου
SOURCE_CANDIDATES = ["source"]

# 2. Διαβάζουμε το parquet και κρατάμε μόνο το en-el
df = pd.read_parquet(PARQUET_PATH)
df = df[df["lang_pair"].astype(str).str.strip() == LANG_PAIR].copy()
df["id"] = df["id"].astype(str).str.strip()

source_col = next((c for c in SOURCE_CANDIDATES if c in df.columns), None)

print(f"Φορτώθηκαν {len(df)} γραμμές για lang_pair='{LANG_PAIR}' ({df['id'].nunique()} μοναδικά id).")
print(f"Στήλες: {df.columns.tolist()}\n")


def show_block(title: str, text) -> None:
    print(f"── {title} " + "─" * (WRAP_WIDTH - len(title) - 4))
    if text is None or (isinstance(text, float) and pd.isna(text)):
        print("(κενό)")
    else:
        for paragraph in str(text).splitlines() or [""]:
            print(textwrap.fill(paragraph, width=WRAP_WIDTH) if paragraph else "")
    print()


def show_id(query_id: str) -> None:
    rows = df[df["id"] == query_id.strip()]
    if rows.empty:
        print(f"[!] Δεν βρέθηκε id = '{query_id}' για {LANG_PAIR}.\n")
        return

    for i, (_, row) in enumerate(rows.iterrows(), start=1):
        print("=" * WRAP_WIDTH)
        header = f"ID: {row['id']}   |   lang_pair: {row['lang_pair']}"
        if len(rows) > 1:
            header += f"   |   εγγραφή {i}/{len(rows)}"
        print(header)
        print("=" * WRAP_WIDTH)
        if source_col:
            show_block(f"SOURCE ({source_col})", row[source_col])
        show_block("MASC (αρσενική μετάφραση)", row.get("masc"))
        show_block("FEM (θηλυκή μετάφραση)", row.get("fem"))


# 3. Είτε id από command line, είτε interactive loop
if len(sys.argv) > 1:
    for arg in sys.argv[1:]:
        show_id(arg)
else:
    while True:
        query = input("Δώσε id (ή 'q' για έξοδο): ").strip()
        if query.lower() in {"q", "quit", "exit", ""}:
            break
        show_id(query)