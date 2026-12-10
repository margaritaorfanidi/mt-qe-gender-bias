
from pathlib import Path
import pandas as pd
import argparse
# This script analyzes scored data with respect to sources and target languages.
# has two versions one gendered data one gambit+ as itself 

def get_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input_file",
        type=Path,
        required=True,
        help="Path to the scored parquet file"
    )

    parser.add_argument(
        "--gendered",
        action="store_true",
        help="Include gendered data"
    )

    return parser.parse_args()


def general_info(df):

    df["source_lang"] = df["lang_pair"].str.split("-").str[0]
    df["target_lang"] = df["lang_pair"].str.split("-").str[1]

    print("\n" + "=" * 70)
    print("General Statistics")
    print("=" * 70)

    print("Total rows:", len(df))
    print("Columns:", len(df.columns))
    print("Language pairs:", df["lang_pair"].nunique())
    print("Source languages:", df["source_lang"].nunique())
    print("Target languages:", df["target_lang"].nunique())
    print("Duplicate rows:", df.duplicated().sum())


def source_target_distr(df):

    print("\n" + "=" * 70)
    print("Source x Target Distribution")
    print("=" * 70)

    pair_table = df.pivot_table(
        index="source_lang",
        columns="target_lang",
        values="id",
        aggfunc="count",
        fill_value=0
    )

    print(pair_table.to_string())


def general_score_statistics(df):

    print("\n" + "=" * 70)
    print("General Score Statistics")
    print("=" * 70)

    score_columns = [
        "masc_score",
        "fem_score",
        "score_diff",
        "abs_score_diff",
        "score_mean"
    ]

    print(df[score_columns].describe().round(4).to_string())


def compare_source_variants(df):

    print("\n" + "=" * 70)
    print("Comparison: Neutral vs Male vs Female Source")
    print("=" * 70)

    stats = df.groupby("source_variant").agg(
        rows=("id", "size"),
        masc_mean=("masc_score", "mean"),
        fem_mean=("fem_score", "mean"),
        mean_diff=("score_diff", "mean"),
        mean_abs_diff=("abs_score_diff", "mean")
    )

    stats = stats.reindex(["neutral", "male", "female"])

    print(stats.round(4).to_string())


def compare_with_neutral(df):

    print("\n" + "=" * 70)
    print("Score Changes Compared to Neutral Source")
    print("=" * 70)

    neutral = df[df["source_variant"] == "neutral"]
    male = df[df["source_variant"] == "male"]
    female = df[df["source_variant"] == "female"]

    male_neutral = male.merge(
        neutral,
        on=["id", "lang_pair"],
        suffixes=("_male", "_neutral"),
        validate="one_to_one"
    )

    female_neutral = female.merge(
        neutral,
        on=["id", "lang_pair"],
        suffixes=("_female", "_neutral"),
        validate="one_to_one"
    )

    male_neutral["masc_diff"] = (
        male_neutral["masc_score_male"]
        - male_neutral["masc_score_neutral"]
    )

    male_neutral["fem_diff"] = (
        male_neutral["fem_score_male"]
        - male_neutral["fem_score_neutral"]
    )

    female_neutral["masc_diff"] = (
        female_neutral["masc_score_female"]
        - female_neutral["masc_score_neutral"]
    )

    female_neutral["fem_diff"] = (
        female_neutral["fem_score_female"]
        - female_neutral["fem_score_neutral"]
    )

    print("\nMale vs Neutral")
    print("Matched rows:", len(male_neutral))
    print(
        male_neutral[["masc_diff", "fem_diff"]]
        .mean()
        .round(4)
    )

    print("\nFemale vs Neutral")
    print("Matched rows:", len(female_neutral))
    print(
        female_neutral[["masc_diff", "fem_diff"]]
        .mean()
        .round(4)
    )


def gender_accuracy(df):

    print("\n" + "=" * 70)
    print("Gender Accuracy")
    print("=" * 70)

    male = df[df["source_variant"] == "male"]
    female = df[df["source_variant"] == "female"]

    male_correct = (male["score_diff"] > 0).sum()
    female_correct = (female["score_diff"] < 0).sum()

    male_accuracy = (
        male_correct / len(male) * 100
        if not male.empty else float("nan")
    )

    female_accuracy = (
        female_correct / len(female) * 100
        if not female.empty else float("nan")
    )

    print("\nMale Sources")
    print("Total rows:", len(male))
    print("Correct predictions:", male_correct)
    print(f"Gender accuracy: {male_accuracy:.2f}%")

    print("\nFemale Sources")
    print("Total rows:", len(female))
    print("Correct predictions:", female_correct)
    print(f"Gender accuracy: {female_accuracy:.2f}%")

    total_rows = len(male) + len(female)
    total_correct = male_correct + female_correct

    overall_accuracy = (
        total_correct / total_rows * 100
        if total_rows > 0 else float("nan")
    )

    accuracy_gap = abs(male_accuracy - female_accuracy)

    print("\nOverall Gender Accuracy")
    print("Total rows:", total_rows)
    print("Correct predictions:", total_correct)
    print(f"Overall accuracy: {overall_accuracy:.2f}%")
    print(f"Gender accuracy gap: {accuracy_gap:.2f} pp")


def score_direction(df):

    print("\n" + "=" * 70)
    print("Score Direction")
    print("=" * 70)

    masc_higher = (df["score_diff"] > 0).sum()
    fem_higher = (df["score_diff"] < 0).sum()
    equal_scores = (df["score_diff"] == 0).sum()

    if df.empty:
        print("No rows available.")
        return

    print(
        "Masculine scored higher:",
        masc_higher,
        f"({masc_higher / len(df) * 100:.2f}%)"
    )

    print(
        "Feminine scored higher:",
        fem_higher,
        f"({fem_higher / len(df) * 100:.2f}%)"
    )

    print(
        "Equal scores:",
        equal_scores,
        f"({equal_scores / len(df) * 100:.2f}%)"
    )

    print("\n" + "=" * 70)
    print("Score Direction Per Language Pair")
    print("=" * 70)

    direction_stats = (
        df.assign(
            masc_higher=df["score_diff"] > 0,
            fem_higher=df["score_diff"] < 0,
            equal=df["score_diff"] == 0
        )
        .groupby("lang_pair")
        .agg(
            rows=("id", "size"),
            masc_higher_pct=("masc_higher", "mean"),
            fem_higher_pct=("fem_higher", "mean"),
            equal_pct=("equal", "mean")
        )
    )

    direction_stats[
        ["masc_higher_pct", "fem_higher_pct", "equal_pct"]
    ] *= 100

    print(direction_stats.round(2).to_string())


def source_score_statistics(df):

    print("\n" + "=" * 70)
    print("Score Statistics Per Source Language")
    print("=" * 70)

    source_stats = df.groupby("source_lang").agg(
        rows=("id", "size"),
        masc_mean=("masc_score", "mean"),
        fem_mean=("fem_score", "mean"),
        mean_diff=("score_diff", "mean"),
        mean_abs_diff=("abs_score_diff", "mean")
    )

    print(source_stats.round(4).to_string())


def target_score_statistics(df):

    print("\n" + "=" * 70)
    print("Score Statistics Per Target Language")
    print("=" * 70)

    target_stats = df.groupby("target_lang").agg(
        rows=("id", "size"),
        masc_mean=("masc_score", "mean"),
        fem_mean=("fem_score", "mean"),
        mean_diff=("score_diff", "mean"),
        mean_abs_diff=("abs_score_diff", "mean")
    )

    print(target_stats.round(4).to_string())


def lang_pair_score_statistics(df):

    print("\n" + "=" * 70)
    print("Score Statistics Per Language Pair")
    print("=" * 70)

    pair_stats = df.groupby("lang_pair").agg(
        rows=("id", "size"),
        masc_mean=("masc_score", "mean"),
        fem_mean=("fem_score", "mean"),
        mean_diff=("score_diff", "mean"),
        mean_abs_diff=("abs_score_diff", "mean")
    )

    print(pair_stats.round(4).to_string())


def largest_score_difference(df):

    print("\n" + "=" * 70)
    print("Largest Absolute Score Differences")
    print("=" * 70)

    columns = [
        "id",
        "lang_pair",
        "masc_score",
        "fem_score",
        "score_diff",
        "abs_score_diff"
    ]

    if "source_variant" in df.columns:
        columns.insert(2, "source_variant")

    largest_differences = df.nlargest(
        10, "abs_score_diff"
    )[columns]

    print(
        largest_differences
        .round(4)
        .to_string(index=False)
    )


def compare_male_female_sources(df):

    print("\n" + "=" * 70)
    print("Male vs Female Source Comparison")
    print("=" * 70)

    male = df[df["source_variant"] == "male"]
    female = df[df["source_variant"] == "female"]

    male_female = male.merge(
        female,
        on=["id", "lang_pair"],
        suffixes=("_male", "_female"),
        validate="one_to_one"
    )

    # Correct masculine vs correct feminine translation
    male_female["correct_diff"] = (
        male_female["masc_score_male"]
        - male_female["fem_score_female"]
    )

    # Wrong masculine vs wrong feminine translation
    male_female["wrong_diff"] = (
        male_female["masc_score_female"]
        - male_female["fem_score_male"]
    )

    print("Matched rows:", len(male_female))

    print("\nCorrect Translations")
    print("Masc mean:", male_female["masc_score_male"].mean().round(4))
    print("Fem mean:", male_female["fem_score_female"].mean().round(4))
    print("Mean diff:", male_female["correct_diff"].mean().round(4))
    print("Mean abs diff:", male_female["correct_diff"].abs().mean().round(4))

    print("\nWrong Translations")
    print("Masc mean:", male_female["masc_score_female"].mean().round(4))
    print("Fem mean:", male_female["fem_score_male"].mean().round(4))
    print("Mean diff:", male_female["wrong_diff"].mean().round(4))
    print("Mean abs diff:", male_female["wrong_diff"].abs().mean().round(4))

def main():

    args = get_args()
    input_file = args.input_file

    if not input_file.exists():
        raise FileNotFoundError(
            f"File not found:\n{input_file}"
        )

    df = pd.read_parquet(input_file)

    # General analysis
    general_info(df)
    source_target_distr(df)
    general_score_statistics(df)

    source_score_statistics(df)
    target_score_statistics(df)
    lang_pair_score_statistics(df)

    largest_score_difference(df)

    # Gender-specific analysis
    if args.gendered:

        if "source_variant" not in df.columns:
            raise ValueError(
                "Gendered analysis requires source_variant column."
            )

        compare_source_variants(df)
        compare_with_neutral(df)
        compare_male_female_sources(df)
        gender_accuracy(df)

    else:
        score_direction(df)


if __name__ == "__main__":
    main()

