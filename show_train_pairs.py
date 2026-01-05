import argparse
import json
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Print every pair and its label from a Unicorn JSON train file.",
    )
    parser.add_argument(
        "--train-path",
        default="data/DeepMDatasets/train.json",
        help="Path to the train.json you want to inspect.",
    )
    parser.add_argument(
        "--output",
        help="Optional path for the output text file; defaults to <dataset_dir>/<stem>_pairs.txt.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    path = Path(args.train_path)
    with path.open() as f:
        data = json.load(f)

    if args.output:
        out_path = Path(args.output)
    else:
        out_path = path.parent / f"{path.stem}_pairs.txt"

    with out_path.open("w") as f:
        for idx, (left, right, label) in enumerate(data, start=1):
            f.write(f"Pair #{idx} | label={label}\n")
            f.write(f"LEFT : {left}\n")
            f.write(f"RIGHT: {right}\n")
            f.write("-" * 80 + "\n")

    print(f"Wrote {len(data)} pairs to {out_path}")


if __name__ == "__main__":
    main()
