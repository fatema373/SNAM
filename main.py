"""Run the pipeline: prepare data, clean it, build the network, the feasibility check,
then the robustness check (the main numbers with and without CVC and KKR)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import build_network  # noqa: E402
import clean_data  # noqa: E402
import feasibility  # noqa: E402
import prepare_data  # noqa: E402
import robustness  # noqa: E402


def main():
    prepare_data.main()
    clean_data.main()
    build_network.main()
    feasibility.main()
    robustness.main()


if __name__ == "__main__":
    main()
