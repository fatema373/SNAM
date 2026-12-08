"""Build separate inputs for the multi-company-case experiment."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from src import any_pair_loss_trial as apl, literature_winners as lw, pmp_activity as pa

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / 'data/processed/filtered_partner_trial'
ORIGINAL = ROOT / 'data/processed/cases_clean.parquet'
FILTERED = WORK / 'cases_multi_company.parquet'


def prepare():
    from src import v4_experiment as v4
    WORK.mkdir(parents=True, exist_ok=True)
    cases = pd.read_parquet(ORIGINAL)
    filtered = cases[cases.companies.map(lambda members: len(set(members)) >= 2)].copy()
    filtered.to_parquet(FILTERED, index=False)
    base_make_example = lw.make_example
    def make_example(retained_cases, year):
        return base_make_example(retained_cases, year, known_cases=cases)
    lw.make_example = make_example
    # The experiment trains graph-based activity models separately below.
    v4.rolling_activity = lambda store, examples: {
        year: np.zeros(example['n']) for year, example in examples.items()
    }
    apl.SOURCE = FILTERED
    apl.CACHE = WORK / 'features'
    apl.prepare()


def activity(variant, seed):
    pa.CACHE = WORK / 'activity'
    pa.SOURCE_CACHE = WORK / 'features/prepared.pkl'
    if variant == 'prepare':
        pa.prepare_inputs()
    else:
        pa.rolling(variant, seed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['prepare', 'activity_prepare', 'gnn', 'pmp'])
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        if args.stage == 'prepare':
            prepare()
        else:
            activity('prepare' if args.stage == 'activity_prepare' else args.stage, args.seed)


if __name__ == '__main__':
    main()
