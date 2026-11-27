"""Screen public UK merger notices for possible lead time before EU case forecasts."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
import json
import re
import time
import unicodedata
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import pandas as pd

from src import full_population as fp
from src.any_pair_loss_trial import SOURCE
from src.literature_winners import make_example

OUT = fp.ROOT / 'results/analysis/recall_research'
HOST = 'https://www.gov.uk'
LEGAL_SUFFIX = re.compile(r'\b(?:ltd|limited|inc|corp|corporation|plc|llc|llp|ag|se|sa|nv|bv|gmbh)\b$')


def get_json(path):
    for attempt in range(3):
        try:
            with urlopen(HOST + path, timeout=20) as response:
                return json.load(response)
        except (OSError, ValueError):
            if attempt == 2:
                raise
            time.sleep(attempt + 1)


def notices(year):
    path = '/api/search.json?' + urlencode({
        'filter_document_type': 'cma_case', 'filter_case_type': 'mergers',
        'filter_opened_date': f'from:{year}-01-01,to:{year}-12-31',
        'fields': 'link,opened_date', 'count': 500,
    })
    results = get_json(path)
    assert len(results['results']) == results['total']
    with ThreadPoolExecutor(max_workers=4) as pool:
        pages = list(pool.map(get_json, ['/api/content' + r['link'] for r in results['results']]))
    return [dict(title=p['title'], path=p['base_path'], published=p['first_published_at'],
                 latest_update=p.get('public_updated_at'), opened=r['opened_date'])
            for r, p in zip(results['results'], pages)]


def normalize(name):
    name = unicodedata.normalize('NFKD', str(name).casefold())
    name = re.sub(r'[^a-z0-9]+', ' ', name).strip()
    while (shorter := LEGAL_SUFFIX.sub('', name).strip()) != name:
        name = shorter
    return name


def matched_pairs(record, aliases):
    # Screen only the case title and use exact normalized names with unambiguous identities.
    text = re.sub(r'\b(?:merger inquiry|merger investigation|merger case|inquiry)\s*$', '', record['title'],
                  flags=re.IGNORECASE)
    parties = re.split(r'\s*/\s*', text)
    ids = {aliases[alias][0] for p in parties if len(alias := normalize(p)) >= 3
           and len(aliases.get(alias, ())) == 1}
    return combinations(sorted(ids), 2)


def audit(cases, year, records):
    e = make_example(cases, year)
    aliases = defaultdict(list)
    for idx, name in enumerate(e['names']):
        aliases[normalize(name)].append(idx)
    cutoff = pd.Timestamp(year, 1, 1, tz='UTC')
    hits = defaultdict(list)
    timely = 0
    for r in records:
        published = pd.Timestamp(r['published']).tz_convert('UTC')
        if published >= cutoff:
            continue
        timely += 1
        for a, b in matched_pairs(r, aliases):
            hits[a * e['n'] + b].append(r['path'])
    rows = []
    linked = set(e['linked'])
    for key, paths in sorted(hits.items()):
        a, b = divmod(key, e['n'])
        candidates = e['target_cases'].get(key, [])
        rows.append(dict(year=year, company_a=e['names'][a], company_b=e['names'][b],
                         task='repeat' if key in linked else 'first_time', observed=bool(candidates),
                         case_ids='|'.join(candidates), notice_paths='|'.join(paths)))
    metrics = []
    for task in ('first_time', 'repeat'):
        alerts = [r for r in rows if r['task'] == task]
        got = sum(row['observed'] for row in alerts)
        pos = len(fp.positives(e, task))
        metrics.append(dict(year=year, task=task, archive_notices=len(records), pre_cutoff_pages=timely,
                            **fp.confusion_metrics(got, len(alerts), pos, fp.candidate_count(e, task))))
    return rows, metrics


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('years', nargs='+', type=int)
    args = parser.parse_args()
    cases = pd.read_parquet(SOURCE)
    articles, matched, results = [], [], []
    for year in args.years:
        records = notices(year - 1)
        rows, metrics = audit(cases, year, records)
        articles.extend(dict(forecast_year=year, **item) for item in records)
        matched.extend(rows)
        results.extend(metrics)
        print(year, metrics, flush=True)
    fp.atomic_json(OUT / 'cma_notice_index.json', articles)
    pd.DataFrame(matched).to_csv(OUT / 'cma_title_matches.csv', index=False)
    pd.DataFrame(results).to_csv(OUT / 'cma_coverage.csv', index=False)


if __name__ == '__main__':
    run()
