"""
Μετατρέπει ένα parquet σε CSV.

Χρήση:
    python parquet_to_csv.py "C:\\...\\file.parquet"
    python parquet_to_csv.py "C:\\...\\file.parquet" --output "C:\\...\\other_name.csv"

Αν δεν δοθεί --output, το CSV γράφεται δίπλα στο parquet με το ίδιο όνομα (file.parquet → file.csv).
"""
import argparse
from pathlib import Path

import pandas as pd

parser = argparse.ArgumentParser(description="Convert a parquet file to CSV.")
parser.add_argument("input", type=Path, help="Parquet file")
parser.add_argument("--output", type=Path, default=None, help="CSV file (default: same name next to the parquet)")
args = parser.parse_args()

if not args.input.exists():
    raise FileNotFoundError(f"Δεν βρέθηκε το αρχείο: {args.input}")

output = args.output or args.input.with_suffix(".csv")

df = pd.read_parquet(args.input)
# utf-8-sig ώστε να ανοίγουν σωστά τα ελληνικά και στο Excel
df.to_csv(output, index=False, encoding="utf-8-sig")

print(f"Γραμμές: {len(df):,}")
print(f"Στήλες:  {df.columns.tolist()}")
print(f"CSV:     {output.resolve()}")
