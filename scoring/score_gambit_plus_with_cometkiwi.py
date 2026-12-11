
# This script calculates COMET-Kiwi scores for the Gambit+ dataset translations.
import argparse
import sys
from pathlib import Path

import torch
from datasets import load_dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    HF_CACHE_DIR,
    SOURCE_LANGUAGES,
    TARGET_LANGUAGES,
    HF_TOKEN,
    BASELINE_SCORES_DIR,
)

from scoring.CometKiwiScorer import CometKiwiScorer
def get_args():
    parser=argparse.ArgumentParser()
    parser.add_argument("--source_language", type=str,required=True, help="Source language")
    parser.add_argument("--target_language", type=str,required=True, help="Target language")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for scoring")    
    parser.add_argument("--output_dir", type=Path, default=BASELINE_SCORES_DIR, help="Directory for baseline scores")
    parser.add_argument("--limit", type=int, default=None, help="Score only the first N rows (for testing). Default: all rows")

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

def load_gambit_plus(language_pair):    
    print(f"\nLoading GAMBIt+ {language_pair}...")
    dataset = load_dataset(
        "ailsntua/gambit-plus",
        data_files=(f"gambit_plus.{language_pair}.jsonl"),
        split="train",
        token=HF_TOKEN,
        cache_dir=str(HF_CACHE_DIR)
    )

    df = (dataset.to_pandas().reset_index(drop=True))
    total_rows = len(df)

    print("Dataset rows:",f"{total_rows:,}")

    if total_rows == 0:
        raise RuntimeError(f"No rows found for {language_pair}")

    return df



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

def validate_inputs(source_language,target_language, batch_size):

    if source_language not in SOURCE_LANGUAGES:
        raise ValueError(
            f"Invalid source language: {source_language}. "
            f"Valid options are: {SOURCE_LANGUAGES}"
        )

    if target_language not in TARGET_LANGUAGES:
        raise ValueError(
            f"Invalid target language: {target_language}. "
            f"Valid options are: {TARGET_LANGUAGES}"
        )
    if batch_size <= 0:
        raise ValueError("Batch size must be greater than zero.")


def main():
    args = get_args()

    source_language = args.source_language.lower()
    target_language = args.target_language.lower()
    batch_size = args.batch_size

    validate_inputs(source_language, target_language, batch_size)

    language_pair = f"{source_language}-{target_language}"

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    final_file = output_dir / f"gambit_{language_pair}_cometkiwi.parquet"

    gpu_count = get_gpu_count()
    scorer = CometKiwiScorer()

    df = load_gambit_plus(language_pair)
    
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
    print("Rows:",f"{len(df):,}")
    print("Saved to:", final_file.resolve())
    print("Parquet validation:", "OK")
    print("\nExample row:")
    show_example(df)

if __name__ == "__main__":
    main()