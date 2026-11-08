
import argparse
from pathlib import Path

import pandas as pd
import torch
from scoring.CometKiwiScorer import CometKiwiScorer


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_file", type=Path, default=None, help="Path to fine-tuned model checkpoint. If omitted, use original COMET-Kiwi.")
    parser.add_argument("--file", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)

    return parser.parse_args()

# why i use nly one gpu?
def get_gpu_count():
    if torch.cuda.is_available():
        gpu_count = 1      
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    else:
        gpu_count = 0
        print("\nCUDA GPU not available. Using CPU.")

    return gpu_count

def validate_parquet(file_path):
    with open(file_path, "rb") as file:
        start_bytes = file.read(4)
        file.seek(-4, 2)
        end_bytes = file.read(4)

        return start_bytes == b"PAR1" and end_bytes == b"PAR1"



def main():

    args = get_args()

    model_file = args.model_file
    input_file = args.file
    output_dir = args.output_dir

    if not input_file.is_file():
        raise FileNotFoundError(f"File not found: {input_file}")

    if model_file is not None and not model_file.is_file():
        raise FileNotFoundError(f"Model not found: {model_file}")

    output_dir.mkdir(parents=True, exist_ok=True)

    gpu_count = get_gpu_count()

    # Load model
    scorer = CometKiwiScorer(model_file=model_file)

    # Output path
    model_stem = model_file.stem if model_file else "comet-kiwi"
    output_file = output_dir / f"test_{model_stem}_scored.parquet"

    # Load and score test set
    df = pd.read_parquet(input_file)
    df = scorer.score_data(df, gpu_count, batch_size=32)

    # Save results
    df.to_parquet(output_file, index=False)

    if not validate_parquet(output_file):
        raise RuntimeError("Parquet validation failed")

    print("\nScoring completed.")
    print(f"Rows: {len(df):,}")
    print(f"Saved to: {output_file.resolve()}")


if __name__ == "__main__":
    main()
