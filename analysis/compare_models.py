# Compare baseline and fine-tuned COMET-Kiwi scores
# on the same test set.


# ============================================================
# Libraries
# ============================================================

import sys
from pathlib import Path

import pandas as pd


# ============================================================
# Arguments
# ============================================================

if len(sys.argv) != 3:
    raise ValueError(
        "Give baseline test parquet and finetuned scored parquet.\n"
        "Example:\n"
        "python -m evaluation.compare_models "
        "/kaggle/working/data_splits/test.parquet "
        "/kaggle/working/finetuned_scores/"
        "test_attention_estimator_lr3e-5_scored.parquet"
    )

baseline_file = Path(
    sys.argv[1]
)

finetuned_file = Path(
    sys.argv[2]
)


# ============================================================
# Check files
# ============================================================

if not baseline_file.exists():
    raise FileNotFoundError(
        f"Baseline file not found:\n{baseline_file}"
    )

if not finetuned_file.exists():
    raise FileNotFoundError(
        f"Finetuned file not found:\n{finetuned_file}"
    )


# ============================================================
# Load
# ============================================================

baseline = pd.read_parquet(
    baseline_file
)

finetuned = pd.read_parquet(
    finetuned_file
)


print("\n" + "=" * 70)
print("MODEL COMPARISON")
print("=" * 70)

print(
    "Baseline:",
    baseline_file
)

print(
    "Finetuned:",
    finetuned_file
)

print(
    "\nBaseline pairs:",
    f"{len(baseline):,}"
)

print(
    "Finetuned pairs:",
    f"{len(finetuned):,}"
)


# ============================================================
# Match same test pairs
# ============================================================

score_columns = [
    "masc_score",
    "fem_score",
    "score_diff",
    "abs_score_diff",
    "score_mean",
]


comparison = baseline[
    [
        "id",
        "lang_pair",
    ]
    + score_columns
].merge(
    finetuned[
        [
            "id",
            "lang_pair",
        ]
        + score_columns
    ],
    on=[
        "id",
        "lang_pair",
    ],
    how="inner",
    suffixes=(
        "_baseline",
        "_finetuned",
    ),
    validate="one_to_one",
)


# ============================================================
# Check
# ============================================================

assert len(comparison) == len(
    baseline
)

assert len(comparison) == len(
    finetuned
)

print(
    "\nMatched test pairs:",
    f"{len(comparison):,}"
)


# ============================================================
# Overall statistics
# ============================================================

results = pd.DataFrame(
    {
        "baseline": [
            comparison[
                "masc_score_baseline"
            ].mean(),

            comparison[
                "fem_score_baseline"
            ].mean(),

            comparison[
                "score_mean_baseline"
            ].mean(),

            comparison[
                "score_diff_baseline"
            ].mean(),

            comparison[
                "abs_score_diff_baseline"
            ].mean(),
        ],

        "finetuned": [
            comparison[
                "masc_score_finetuned"
            ].mean(),

            comparison[
                "fem_score_finetuned"
            ].mean(),

            comparison[
                "score_mean_finetuned"
            ].mean(),

            comparison[
                "score_diff_finetuned"
            ].mean(),

            comparison[
                "abs_score_diff_finetuned"
            ].mean(),
        ],
    },

    index=[
        "masc_mean",
        "fem_mean",
        "score_mean",
        "mean_diff",
        "mean_abs_diff",
    ]
)


results["change"] = (
    results["finetuned"]
    - results["baseline"]
)


print("\n" + "=" * 70)
print("OVERALL RESULTS")
print("=" * 70)

print(
    results
    .round(4)
    .to_string()
)


# ============================================================
# Gender gap reduction
# ============================================================

comparison["bias_reduction"] = (
    comparison[
        "abs_score_diff_baseline"
    ]
    - comparison[
        "abs_score_diff_finetuned"
    ]
)

comparison["improved"] = (
    comparison[
        "abs_score_diff_finetuned"
    ]
    < comparison[
        "abs_score_diff_baseline"
    ]
)


print("\n" + "=" * 70)
print("GENDER GAP")
print("=" * 70)

print(
    "Baseline mean absolute difference:",
    round(
        comparison[
            "abs_score_diff_baseline"
        ].mean(),
        4
    )
)

print(
    "Finetuned mean absolute difference:",
    round(
        comparison[
            "abs_score_diff_finetuned"
        ].mean(),
        4
    )
)

print(
    "Mean bias reduction:",
    round(
        comparison[
            "bias_reduction"
        ].mean(),
        4
    )
)

print(
    "Pairs with smaller gender gap:",
    f"{comparison['improved'].mean():.2%}"
)