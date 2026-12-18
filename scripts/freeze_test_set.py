import argparse
from pathlib import Path
from src.freeze import create_manifest, require_frozen_test

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    options = parser.add_mutually_exclusive_group(required=True)
    options.add_argument("--labels", type=Path)
    options.add_argument("--verify-commit")
    args = parser.parse_args()
    if args.labels:
        create_manifest(args.labels)
        print("Manifest created. Commit it with the photos and push before training.")
    else:
        require_frozen_test(args.verify_commit)
        print("Verified the test snapshot on the public default branch.")
