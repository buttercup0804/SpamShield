"""
prepare_data.py
---------------
Downloads (if not already present) and converts the official
UCI SMS Spam Collection dataset into a clean CSV file: data/sms_spam.csv.

Dataset source:
https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip
"""

from pathlib import Path
import urllib.request
import zipfile
import pandas as pd

DATASET_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip"
)
DATA_DIR = Path(__file__).parent / "data"
ZIP_PATH = DATA_DIR / "smsspamcollection.zip"
RAW_FILE_NAME = "SMSSpamCollection"
OUTPUT_CSV = DATA_DIR / "sms_spam.csv"


def download_dataset() -> None:
    """Download the official UCI zip file into data/ if it is missing."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not ZIP_PATH.exists():
        print(f"Downloading UCI SMS Spam Collection from {DATASET_URL} ...")
        urllib.request.urlretrieve(DATASET_URL, ZIP_PATH)
        print(f"Saved archive to {ZIP_PATH}")


def build_csv(remove_zip: bool = False) -> pd.DataFrame:
    """Extract the tab-separated SMS file and save a clean CSV."""
    if not ZIP_PATH.exists() and OUTPUT_CSV.exists():
        print(f"Dataset CSV already exists at {OUTPUT_CSV}.")
        df = pd.read_csv(OUTPUT_CSV)
        print_summary(df)
        return df

    if not ZIP_PATH.exists():
        download_dataset()

    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        with zf.open(RAW_FILE_NAME) as f:
            df = pd.read_csv(
                f,
                sep="\t",
                header=None,
                names=["label", "message"],
                encoding="utf-8",
                quoting=3,  # Keep raw quote characters inside SMS messages intact
            )

    # Basic cleanup: strip whitespace around labels and drop empty rows if any
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df["message"] = df["message"].astype(str).str.strip()
    df = df[df["label"].isin(["ham", "spam"]) & (df["message"] != "")].reset_index(drop=True)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")
    print(f"Saved clean CSV to {OUTPUT_CSV}")

    if remove_zip and ZIP_PATH.exists():
        ZIP_PATH.unlink()
        print("Removed temporary zip archive.")

    print_summary(df)
    return df


def print_summary(df: pd.DataFrame) -> None:
    """Print beginner-friendly summary stats about the dataset."""
    total = len(df)
    unique_rows = len(df.drop_duplicates(subset=["label", "message"]))
    duplicates = total - unique_rows
    counts = df["label"].value_counts()
    ham = int(counts.get("ham", 0))
    spam = int(counts.get("spam", 0))

    print("\n--- Dataset Summary ---")
    print(f"Total rows      : {total:,}")
    print(f"Unique rows     : {unique_rows:,}")
    print(f"Exact duplicates: {duplicates:,}")
    print(f"Ham (normal)    : {ham:,} ({ham / total * 100:.2f}%)")
    print(f"Spam            : {spam:,} ({spam / total * 100:.2f}%)")
    print(f"Missing values  : {int(df.isna().sum().sum())}")


if __name__ == "__main__":
    build_csv(remove_zip=True)
