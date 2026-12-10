# Score a local file (parquet or csv) with COMET-Kiwi: the original model or a fine-tuned checkpoint.
# The file needs the columns: source, masc, fem  (and optionally lang_pair).
# If the file has a lang_pair column, each language pair is scored and saved separately.
#
# Run from the project root:
#   python -m scripts.score --input_file data/.../file.parquet
#   python -m scripts.score --input_file data/.../file.parquet --model_file models/exp1.ckpt

import argparse
from pathlib import Path

import pandas as pd

from config import BASELINE_SCORES_DIR, FINETUNED_SCORES_DIR, SOURCE_LANGUAGES, TARGET_LANGUAGES
from mtqe.models.cometkiwi.model import CometKiwi
from mtqe.scoring import score_gender_pairs
from mtqe.utils import get_gpu_count, show_example, validate_parquet

REQUIRED_COLUMNS = ["source", "masc", "fem"]


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_file", type=Path, required=True,
                        help="Parquet or CSV file to score")
    parser.add_argument("--model_file", type=Path, default=None,
                        help="Fine-tuned checkpoint (.ckpt). If omitted, use the original COMET-Kiwi")
    parser.add_argument("--source_language", type=str, default="en",
                        help="Source language of the pairs to score (only used if the file has lang_pair)")
    parser.add_argument("--target_language", type=str, default=None,
                        help="Target language (default: all target languages found in the file)")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for scoring")
    parser.add_argument("--output_dir", type=Path, default=None,
                        help="Output folder (default: baseline_scores or finetuned_scores from config.py)")
    parser.add_argument("--limit", type=int, default=None, help="Score only the first N rows (for testing)")
    parser.add_argument("--overwrite", action="store_true",
                        help="Score again language pairs that already have an output file")

    return parser.parse_args()


def load_input_file(input_file):
    print(f"\nLoading {input_file.name}...")

    if not input_file.is_file():
        raise FileNotFoundError(f"Input file not found: {input_file}")

    suffix = input_file.suffix.lower()
    if suffix == ".parquet":
        df = pd.read_parquet(input_file)
    elif suffix == ".csv":
        df = pd.read_csv(input_file, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    else:
        raise ValueError(f"Unsupported file type: {input_file.suffix} (use .parquet or .csv)")

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise KeyError(f"Missing columns in input file: {missing}. Columns found: {df.columns.tolist()}")

    if "lang_pair" in df.columns:
        df["lang_pair"] = df["lang_pair"].astype(str).str.strip()

    print("File rows:", f"{len(df):,}")
    return df


def get_language_pairs(df, source_language, target_language):
    """Return the language pairs to score, or [None] if the file has no lang_pair column."""
    if "lang_pair" not in df.columns:
        return [None]

    if source_language not in SOURCE_LANGUAGES:
        raise ValueError(f"Invalid source language: {source_language}. Valid options are: {SOURCE_LANGUAGES}")

    if target_language:
        target_languages = [target_language.lower()]
    else:
        prefix = f"{source_language}-"
        target_languages = sorted(lp[len(prefix):] for lp in df["lang_pair"].unique() if lp.startswith(prefix))

    for language in target_languages:
        if language not in TARGET_LANGUAGES:
            raise ValueError(f"Invalid target language: {language}. Valid options are: {TARGET_LANGUAGES}")

    pairs = [f"{source_language}-{language}" for language in target_languages]
    print(f"Language pairs to score ({len(pairs)}): {pairs}")
    return pairs


def main():
    args = get_args()

    if args.batch_size <= 0:
        raise ValueError("Batch size must be greater than zero.")

    if args.model_file is not None and not args.model_file.is_file():
        raise FileNotFoundError(f"Model not found: {args.model_file}")

    model_name = args.model_file.stem if args.model_file else "cometkiwi"

    output_dir = args.output_dir
    if output_dir is None:
        output_dir = FINETUNED_SCORES_DIR if args.model_file else BASELINE_SCORES_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    df_all = load_input_file(args.input_file)
    language_pairs = get_language_pairs(df_all, args.source_language, args.target_language)

    gpu_count = get_gpu_count()
    model = CometKiwi(model_file=args.model_file)   # loaded once for all language pairs

    done, skipped = [], []
    for i, language_pair in enumerate(language_pairs, start=1):
        name = language_pair or "all"
        final_file = output_dir / f"{args.input_file.stem}_{name}_{model_name}.parquet"

        print("\n" + "#" * 70)
        print(f"[{i}/{len(language_pairs)}] {name}")
        print("#" * 70)

        # Skip pairs that were already scored (e.g. by a previous run that stopped)
        if final_file.exists() and not args.overwrite and args.limit is None:
            print(f"Already scored, skipping: {final_file.name}  (use --overwrite to score again)")
            skipped.append(name)
            continue

        if language_pair is None:
            df = df_all.reset_index(drop=True)
        else:
            df = df_all[df_all["lang_pair"] == language_pair].reset_index(drop=True)

        if len(df) == 0:
            raise RuntimeError(f"No rows found for {name}")

        if args.limit is not None:
            df = df.head(args.limit).copy()
            print(f"Scoring only the first {len(df)} rows")

        print("Rows:", f"{len(df):,}")
        if "source_variant" in df.columns:
            print("Rows per source_variant:", df["source_variant"].value_counts().to_dict())

        df = score_gender_pairs(model, df, gpu_count, batch_size=args.batch_size)

        df.to_parquet(final_file, index=False)
        if not validate_parquet(final_file):
            raise RuntimeError("Parquet validation failed.")

        print("\n" + "=" * 70)
        print(f"{name} FINISHED")
        print("=" * 70)
        print("Saved to:", final_file.resolve())
        print("\nExample row:")
        show_example(df)
        done.append(name)

    print("\n" + "=" * 70)
    print("ALL DONE")
    print("=" * 70)
    print("Model:", args.model_file or CometKiwi.MODEL_NAME)
    print(f"Scored now: {len(done)}  {done}")
    if skipped:
        print(f"Skipped (already scored): {len(skipped)}  {skipped}")
    print("Output folder:", output_dir.resolve())


if __name__ == "__main__":
    main()
