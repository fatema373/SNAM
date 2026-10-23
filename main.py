"""Run the pipeline: prepare data, clean it, build the network, then the feasibility check."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import build_network  # noqa: E402
import clean_data  # noqa: E402
import feasibility  # noqa: E402
import prepare_data  # noqa: E402


def main():
    prepare_data.main()
    clean_data.main()
    build_network.main()
    feasibility.main()


if __name__ == "__main__":
    main()
