
# This script calculates COMET-Kiwi scores for a local file (parquet or csv) that you give it,
# e.g. gambit_plus_gendered_sources_all_targets.parquet (neutral / female / male sources).
# It scores one language pair (--target_language) or, if none is given, all pairs of the file one after
# the other, with the same scorer as the baseline. One output file per language pair.
import argparse
import sys
from pathlib import Path

import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    SOURCE_LANGUAGES,
    TARGET_LANGUAGES,
)

from scoring.CometKiwi.CometKiwiScorer import CometKiwiScorer

REQUIRED_COLUMNS = ["lang_pair", "source", "masc", "fem"]
SOURCE_LANGUAGE = "en"   # το αρχείο έχει μόνο αγγλικό source

GAMBIT_PLUS_DIR = Path(
    r"C:\Users\PGR0107O\OneDrive - AholdDelhaize.com\Desktop\project\data\train_data\Gambit+"
)
DEFAULT_INPUT_FILE = GAMBIT_PLUS_DIR / "gendered_sources" / "gambit_plus_gendered_sources_all_targets.parquet"
DEFAULT_OUTPUT_DIR = GAMBIT_PLUS_DIR / "gendered_scores"


def get_args():
    parser=argparse.ArgumentParser()
    parser.add_argument("--input_file", type=Path, default=DEFAULT_INPUT_FILE,
                        help="Parquet or CSV file to score (default: gendered_sources parquet)")
    parser.add_argument("--target_language", type=str, default=None,
                        help="Target language (default: all target languages found in the file, one after the other)")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for scoring")
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR,
                        help="Directory for the scores (default: Gambit+/gendered_scores)")
    parser.add_argument("--limit", type=int, default=None, help="Score only the first N rows (for testing)")
    parser.add_argument("--overwrite", action="store_true",
                        help="Score again language pairs that already have an output file")

    return parser.parse_args()


def get_gpu_count():
    if torch.cuda.is_available():
        print("CUDA GPU available.")
        print("Number of GPUs used:", 1)
        print("GPU 0:", torch.cuda.get_device_name(0)
        )
        return 1
    else:
        print("CUDA GPU not available. Using CPU.")
        return 0


def load_input_file(input_file):
    print(f"\nLoading {input_file.name}...")

    if not input_file.exists():
        raise FileNotFoundError(f"Input file not found: {input_file}")

    if input_file.suffix.lower() == ".parquet":
        df = pd.read_parquet(input_file)
    elif input_file.suffix.lower() == ".csv":
        df = pd.read_csv(input_file, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    else:
        raise ValueError(f"Unsupported file type: {input_file.suffix} (use .parquet or .csv)")

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise KeyError(f"Missing columns in input file: {missing}. Columns found: {df.columns.tolist()}")

    df["lang_pair"] = df["lang_pair"].astype(str).str.strip()
    print("File rows:", f"{len(df):,}")
    return df


def select_language_pair(df, language_pair):
    pair_df = df[df["lang_pair"] == language_pair].reset_index(drop=True)
    total_rows = len(pair_df)

    print("Dataset rows:",f"{total_rows:,}")
    if "source_variant" in pair_df.columns:
        print("Rows per source_variant:", pair_df["source_variant"].value_counts().to_dict())

    if total_rows == 0:
        raise RuntimeError(f"No rows found for {language_pair}")

    return pair_df


def validate_parquet(file_path):
    with open(file_path, "rb") as file:
        start_bytes = file.read(4)
        file.seek(-4, 2)
        end_bytes = file.read(4)

    return start_bytes == b"PAR1" and end_bytes == b"PAR1"


def show_example(df):
    example = (df.head(1)).iloc[0]
    for column in example.index:
        print(f"{column}: {example[column]}")

def validate_inputs(source_language, target_languages, batch_size):

    if source_language not in SOURCE_LANGUAGES:
        raise ValueError(
            f"Invalid source language: {source_language}. "
            f"Valid options are: {SOURCE_LANGUAGES}"
        )

    for target_language in target_languages:
        if target_language not in TARGET_LANGUAGES:
            raise ValueError(
                f"Invalid target language: {target_language}. "
                f"Valid options are: {TARGET_LANGUAGES}"
            )
    if batch_size <= 0:
        raise ValueError("Batch size must be greater than zero.")


def main():
    args = get_args()

    source_language = SOURCE_LANGUAGE
    batch_size = args.batch_size
    input_file = args.input_file

    df_all = load_input_file(input_file)

    # Χωρίς --target_language: όλες οι γλώσσες του αρχείου με αυτό το source (π.χ. όλα τα en-*)
    if args.target_language:
        target_languages = [args.target_language.lower()]
    else:
        prefix = f"{source_language}-"
        pairs = sorted(lp for lp in df_all["lang_pair"].unique() if lp.startswith(prefix))
        target_languages = [lp[len(prefix):] for lp in pairs]
        print(f"No --target_language given: scoring all {len(target_languages)} pairs: {pairs}")

    validate_inputs(source_language, target_languages, batch_size)

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    gpu_count = get_gpu_count()
    scorer = CometKiwiScorer()   # φορτώνεται μία φορά για όλες τις γλώσσες

    done, skipped = [], []
    for i, target_language in enumerate(target_languages, start=1):
        language_pair = f"{source_language}-{target_language}"
        final_file = output_dir / f"{input_file.stem}_{language_pair}_cometkiwi.parquet"

        print("\n" + "#" * 70)
        print(f"[{i}/{len(target_languages)}] {language_pair}")
        print("#" * 70)

        # Αν έχει ήδη βαθμολογηθεί (π.χ. από προηγούμενο τρέξιμο που σταμάτησε), το προσπερνάμε
        if final_file.exists() and not args.overwrite and args.limit is None:
            print(f"Already scored, skipping: {final_file.name}  (use --overwrite to score again)")
            skipped.append(language_pair)
            continue

        df = select_language_pair(df_all, language_pair)

        if args.limit is not None:
            df = df.head(args.limit).copy()
            print(f"Scoring only the first {len(df)} rows for language pair: {language_pair}")

        df = scorer.score_data(df, gpu_count, batch_size=batch_size)

        df.to_parquet(final_file, index=False)

        if not validate_parquet(final_file):
            raise RuntimeError("Parquet validation failed.")

        print("\n" + "=" * 70)
        print(f"{language_pair} FINISHED")
        print("=" * 70)
        print("Input:", input_file.resolve())
        print("Rows:",f"{len(df):,}")
        print("Saved to:", final_file.resolve())
        print("Parquet validation:", "OK")
        print("\nExample row:")
        show_example(df)
        done.append(language_pair)

    print("\n" + "=" * 70)
    print("ALL DONE")
    print("=" * 70)
    print(f"Scored now: {len(done)}  {done}")
    if skipped:
        print(f"Skipped (already scored): {len(skipped)}  {skipped}")
    print("Output folder:", output_dir.resolve())

if __name__ == "__main__":
    main()
