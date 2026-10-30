"""Prepare/clean merger data, export the extended graph, and regenerate diagnostics.

Does not retrain models or regenerate their historical metrics/visualizations.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import build_network  # noqa: E402
import build_sector_graph  # noqa: E402
import clean_data  # noqa: E402
import feasibility  # noqa: E402
import prepare_data  # noqa: E402
import robustness  # noqa: E402


def main():
    prepare_data.main()
    clean_data.main()
    build_sector_graph.main()
    build_network.main()
    feasibility.main()
    robustness.main()


if __name__ == "__main__":
    main()
