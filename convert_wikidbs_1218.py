"""Convert wikidbs_1218 CSV labels into Unicorn JSON format.

Example:
  python convert_wikidbs_1218.py \\
    --dataset-root /home/mengshi/table_quality/datasets_joint_discovery_integration/wikidbs_1218 \\
    --out-dir data/wikidbs_1218_unicorn
"""

import argparse
from pathlib import Path

from unicorn.adapters import wikidbs_1218


def parse_args():
    p = argparse.ArgumentParser(description="Convert wikidbs_1218 to Unicorn JSON datasets.")
    p.add_argument(
        "--dataset-root",
        type=str,
        default=None,
        help="Path to wikidbs_1218 (contains datalake_plus/ and label_plus/).",
    )
    p.add_argument(
        "--out-dir",
        type=str,
        default="data/wikidbs_1218_unicorn",
        help="Output directory for generated <task>/(train|valid|test).json files.",
    )
    p.add_argument(
        "--tasks",
        type=str,
        default="entity_matching schema_matching unionable_table_search joinable_table_search",
        help="Space-separated task names.",
    )
    p.add_argument(
        "--splits",
        type=str,
        default="train valid test",
        help="Space-separated splits (train valid test).",
    )
    p.add_argument("--row-max-cols", type=int, default=20)
    p.add_argument("--col-sample-size", type=int, default=16)
    p.add_argument("--max-cell-chars", type=int, default=80)
    p.add_argument("--table-max-cols", type=int, default=30)
    p.add_argument("--table-max-col-chars", type=int, default=60)
    p.add_argument(
        "--no-cache-tables",
        action="store_true",
        help="Disable caching DataFrames (slower but lower memory).",
    )
    return p.parse_args()


def main():
    args = parse_args()

    dataset_root = args.dataset_root
    if dataset_root is None:
        guessed = wikidbs_1218.guess_default_wikidbs_1218_root()
        if guessed is None:
            raise SystemExit("Please provide --dataset-root (failed to guess a default path).")
        dataset_root = str(guessed)

    dataset_root_path = Path(dataset_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = [t for t in args.tasks.split(" ") if t]
    splits = [s for s in args.splits.split(" ") if s]

    manifest = {}
    for task in tasks:
        if task not in wikidbs_1218.SUPPORTED_TASKS:
            raise SystemExit("Unsupported task: {} (supported: {})".format(task, sorted(wikidbs_1218.SUPPORTED_TASKS)))
        manifest[task] = {}
        for split in splits:
            out_path = wikidbs_1218.convert_and_write(
                dataset_root_path,
                out_dir,
                task,
                split,
                cache_tables=(not args.no_cache_tables),
                row_max_cols=args.row_max_cols,
                col_sample_size=args.col_sample_size,
                max_cell_chars=args.max_cell_chars,
                table_max_cols=args.table_max_cols,
                table_max_col_chars=args.table_max_col_chars,
            )
            manifest[task][split] = str(out_path)
            print("[OK] {} {} -> {}".format(task, split, out_path))

    manifest_path = out_dir / "manifest.json"
    import json

    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print("[OK] wrote manifest: {}".format(manifest_path))


if __name__ == "__main__":
    main()

