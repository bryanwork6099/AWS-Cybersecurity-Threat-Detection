from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "dataset" / "raw"
OUTPUT_FILE = ROOT / "models" / "multiclass_class_distribution.csv"

CHUNK_SIZE = 100_000

CAPTURE_SPLITS = {
    "Monday-WorkingHours.pcap_ISCX.csv": "TRAIN",
    "Tuesday-WorkingHours.pcap_ISCX.csv": "TRAIN",
    "Wednesday-workingHours.pcap_ISCX.csv": "TRAIN",

    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv": "VALIDATION",
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv": "VALIDATION",

    "Friday-WorkingHours-Morning.pcap_ISCX.csv": "TEST",
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv": "TEST",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv": "TEST",
}


def main():
    print("=" * 75)
    print("MULTICLASS ATTACK DISTRIBUTION AUDIT")
    print("=" * 75)

    results = []

    for filename, split in CAPTURE_SPLITS.items():
        filepath = RAW_DIR / filename

        if not filepath.exists():
            raise FileNotFoundError(filepath)

        print(f"\nInspecting: {filename}")

        header = pd.read_csv(filepath, nrows=0)
        label_column = next(
            col for col in header.columns
            if col.strip().lower() == "label"
        )

        counts = {}

        for chunk in pd.read_csv(
            filepath,
            usecols=[label_column],
            chunksize=CHUNK_SIZE,
        ):
            labels = chunk[label_column].astype(str).str.strip()
            chunk_counts = labels.value_counts()

            for label, count in chunk_counts.items():
                counts[label] = counts.get(label, 0) + int(count)

        for label, count in counts.items():
            results.append({
                "Split": split,
                "CaptureFile": filename,
                "OriginalLabel": label,
                "Records": count,
            })

    result = pd.DataFrame(results)

    result.to_csv(OUTPUT_FILE, index=False)

    pivot = result.pivot_table(
        index="OriginalLabel",
        columns="Split",
        values="Records",
        aggfunc="sum",
        fill_value=0,
    )

    for split in ["TRAIN", "VALIDATION", "TEST"]:
        if split not in pivot.columns:
            pivot[split] = 0

    pivot = pivot[["TRAIN", "VALIDATION", "TEST"]]
    pivot["TOTAL"] = pivot.sum(axis=1)

    print("\nATTACK FAMILY DISTRIBUTION BY SPLIT")
    print("=" * 75)
    print(pivot.sort_values("TOTAL", ascending=False).to_string())

    print("\nTOTAL RECORDS BY SPLIT")
    print("=" * 75)
    print(pivot[["TRAIN", "VALIDATION", "TEST"]].sum().to_string())

    print("\nUnique original labels:", len(pivot))
    print("Saved report:", OUTPUT_FILE)
    print("\nTest data inspected for distribution only: YES")
    print("Test data used for training or model selection: NO")
    print("\nMULTICLASS DISTRIBUTION AUDIT COMPLETED.")


if __name__ == "__main__":
    main()
