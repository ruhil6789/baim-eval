
from pathlib import Path

from baim_eval.datasets.proteingym import load_proteingym_assay
from baim_eval.datasets.splits import position_grouped_split


REFERENCE = (
    "EVPFKVVAQFPYKSDYEDDLNFEKDQEIIVTSVEDAEWYFGEYQDSNGDVIEGIFPKSFVAVQG"
)

DATA_PATH = Path(
    "data/proteingym/processed/"
    "BBC1_YEAST_Tsuboyama_2023_1TG0.csv"
)

OUTPUT_DIR = Path("data/proteingym/processed/bbc1_splits")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = load_proteingym_assay(
    DATA_PATH,
    reference_sequence=REFERENCE,
    single_mutants_only=True,
)

train, validation, test = position_grouped_split(df, seed=42)

for name, split in [
    ("train", train),
    ("validation", validation),
    ("test", test),
]:
    path = OUTPUT_DIR / f"{name}.csv"
    split.to_csv(path, index=False)

    print(f"\n{name.upper()}")
    print("Variants:", len(split))
    print("Unique positions:", split["mutant"].str.extract(r"(\d+)")[0].nunique())
    print("Binary labels:")
    print(split["DMS_score_bin"].value_counts().sort_index())
    print("Saved:", path)

print("\nSplit sizes:")
print({
    "train": len(train),
    "validation": len(validation),
    "test": len(test),
})

print("\nTotal:", len(train) + len(validation) + len(test))
