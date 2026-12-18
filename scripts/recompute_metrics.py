import argparse
import json
from pathlib import Path

from src.metrics import from_predictions

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calculate metrics from saved predictions only.")
    parser.add_argument("predictions", type=Path)
    print(json.dumps(from_predictions(parser.parse_args().predictions), indent=2))
