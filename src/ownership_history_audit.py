"""Count cutoff-era affiliate links that can support group-to-group features."""
from collections import Counter, defaultdict
from itertools import combinations, product
import sys

import pandas as pd

from src import full_population as fp
from src.any_pair_loss_trial import SOURCE
from src.gleif_coverage import OUT, START, END, TYPE
from src.literature_winners import make_example


def audit(year, example):
    entities = pd.read_csv(OUT / f'{year}_gleif_entities.csv', dtype=str)
    parents = pd.read_csv(OUT / f'{year}_gleif_parents.csv', dtype=str)
    parent = {}
    for lei, group in parents.groupby(START):
        for relation in ('IS_ULTIMATELY_CONSOLIDATED_BY', 'IS_DIRECTLY_CONSOLIDATED_BY'):
            ids = group.loc[group[TYPE].eq(relation), END].unique()
            if len(ids) == 1:
                parent[lei] = ids[0]
                break
    ids = {r.company: r.lei for r in entities.itertuples()}
    affiliation = []
    for i, name in enumerate(example['names']):
        lei = ids.get(name)
        affiliation.append(parent.get(lei, lei) if lei else f'unmapped-{i}')

    by_group = defaultdict(list)
    for i, group in enumerate(affiliation):
        by_group[group].append(i)

    n = example['n']
    linked = set(example['linked'])
    group_edges = Counter(tuple(sorted((affiliation[k // n], affiliation[k % n]))) for k in linked)
    flagged_first = set()
    flagged_repeat = set()
    for (a_group, b_group), distinct in group_edges.items():
        if len(by_group[a_group]) == len(by_group[b_group]) == 1:
            continue
        pairs = (combinations(by_group[a_group], 2) if a_group == b_group
                 else product(by_group[a_group], by_group[b_group]))
        for a, b in pairs:
            u, v = sorted((a, b))
            key = u * n + v
            if key not in linked:
                flagged_first.add(key)
            elif distinct > 1:
                flagged_repeat.add(key)

    result = []
    for task, keys in [('first_time', flagged_first), ('repeat', flagged_repeat)]:
        positive = set(fp.positives(example, task))
        result.append(dict(year=year, task=task, known_companies=n, eligible=fp.candidate_count(example, task),
                           group_history_flags=len(keys), positives=len(positive),
                           positives_with_affiliate_history=len(keys & positive)))
    return result


if __name__ == '__main__':
    cases = pd.read_parquet(SOURCE)
    for value in sys.argv[1:]:
        year = int(value)
        rows = pd.DataFrame(audit(year, make_example(cases, year)))
        rows.to_csv(OUT / f'{year}_ownership_history.csv', index=False)
        print(rows.to_string(index=False))
