import argparse
import json
from pathlib import Path

from bi_agent.data import load_olist_to_sqlite


def main():
    parser = argparse.ArgumentParser(description="Import the five Olist CSVs and verify the analysis views.")
    parser.add_argument("--csv-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--db", type=Path, default=Path("data/olist.db"))
    args = parser.parse_args()
    try:
        profile = load_olist_to_sqlite(args.csv_dir, args.db)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Import failed: {error}\n")
    print(json.dumps(profile, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
