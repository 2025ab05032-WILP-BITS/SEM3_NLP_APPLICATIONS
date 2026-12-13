"""
Prepare a downloaded JFLEG corpus for inspection.
Download the JFLEG dataset from the assignment's Kaggle link manually,
unzip it, then pass the extracted directory to this script.
This script does not fabricate training labels or fine-tune a model.
"""
import argparse, csv
from pathlib import Path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset_dir", help="Directory containing extracted JFLEG files")
    parser.add_argument("--output", default="data/jfleg_manifest.csv")
    args = parser.parse_args()
    base = Path(args.dataset_dir)
    files = [p for p in base.rglob("*") if p.is_file()]
    if not files:
        raise SystemExit("No files found. Check the extracted dataset directory.")
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["relative_path", "extension", "bytes"])
        for p in files:
            writer.writerow([str(p.relative_to(base)), p.suffix.lower(), p.stat().st_size])
    print(f"Indexed {len(files)} files into {out}")
    print("Inspect the dataset's source/reference structure before building train/dev/test pairs.")

if __name__ == "__main__":
    main()
