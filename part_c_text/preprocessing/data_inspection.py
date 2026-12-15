from pathlib import Path
from collections import defaultdict
import hashlib

PROJECT_PATH = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_PATH / "data" / "SANAD"

CLASSES = ["Culture", "Finance", "Medical", "Politics", "Religion", "Sports", "Tech"]


def main():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset folder was not found: {DATASET_PATH}")

    for class_name in CLASSES:
        if not (DATASET_PATH / class_name).is_dir():
            raise FileNotFoundError(f"{class_name} folder was not found!")

    print("Dataset folder and all class folders found successfully.\n")

    class_counts = {}
    empty_files = []
    unreadable_files = []
    hashes = defaultdict(list)

    processed = 0

    for class_name in CLASSES:
        txt_files = sorted((DATASET_PATH / class_name).glob("*.txt"))
        class_counts[class_name] = len(txt_files)

        for file_path in txt_files:
            processed += 1

            if processed % 5000 == 0:
                print(f"Processed {processed} files...")

            try:
                content = file_path.read_text(encoding="utf-8").strip()
            except (UnicodeDecodeError, OSError):
                unreadable_files.append(file_path)
                continue

            if not content:
                empty_files.append(file_path)
                continue

            article_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
            hashes[article_hash].append((class_name, file_path))

if __name__ == "__main__":
    main()