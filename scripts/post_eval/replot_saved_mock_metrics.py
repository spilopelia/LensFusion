#!/usr/bin/env python3
"""Re-render saved scalar and radial reports without measurements or mass refits."""
from pathlib import Path
import argparse
import json
import sys

import matplotlib
matplotlib.use("Agg")

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from utils.mock_evaluation_report import replot_saved_mock_evaluation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--report-prefix", default="mock_population")
    args = parser.parse_args()
    result = replot_saved_mock_evaluation(input_root=args.input_root,
        output_root=args.output_root, report_prefix=args.report_prefix)
    print(json.dumps(result["provenance"], indent=2))


if __name__ == "__main__":
    main()
