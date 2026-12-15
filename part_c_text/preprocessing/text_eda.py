from pathlib import Path
from collections import Counter
import pandas as pd

PROJECT_PATH = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_PATH / "data" / "SANAD"
PREPARED_PATH = PROJECT_PATH / "results" / "prepared_data"
EDA_PATH = PROJECT_PATH / "results" / "eda"

CLASSES = ["Culture", "Finance", "Medical", "Politics", "Religion", "Sports", "Tech"]
TOP_N = 15


def length_stats(df):
    stats = df.groupby("label")["words"].agg(
        ["count", "mean", "median", "min", "max", "std"]
    ).round(1)

    return stats.reindex(CLASSES)


def main():
    EDA_PATH.mkdir(parents=True, exist_ok=True)

    for name in ["train.csv", "validation.csv", "test.csv"]:
        if not (PREPARED_PATH / name).exists():
            raise FileNotFoundError(
                f"Run prepare_dataset.py first. Missing: {name}"
            )

    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset folder was not found: {DATASET_PATH}")

    train_df = pd.read_csv(PREPARED_PATH / "train.csv")

    raw_records = []

    for class_name in CLASSES:
        for file_path in sorted((DATASET_PATH / class_name).glob("*.txt")):
            try:
                text = file_path.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue

            raw_records.append({
                "label": class_name,
                "words": len(text.split())
            })

    raw_df = pd.DataFrame(raw_records)

    raw_stats = length_stats(raw_df)

    raw_stats.to_csv(EDA_PATH / "raw_length_stats.csv")

    train_df["text"] = train_df["text"].fillna("")
    train_df["words"] = train_df["text"].str.split().str.len()

    cleaned_stats = length_stats(train_df)

    cleaned_stats.to_csv(EDA_PATH / "cleaned_length_stats.csv")

    top_rows = []

    for class_name in CLASSES:
        class_counter = Counter()

        for text in train_df.loc[train_df["label"] == class_name, "text"]:
            class_counter.update(text.split())

        for rank, (word, freq) in enumerate(
            class_counter.most_common(TOP_N),
            start=1
        ):
            top_rows.append({
                "class": class_name,
                "rank": rank,
                "word": word,
                "count": freq
            })

    pd.DataFrame(top_rows).to_csv(
        EDA_PATH / "top_words_per_class.csv",
        index=False,
        encoding="utf-8-sig"
    )


if __name__ == "__main__":
    main()