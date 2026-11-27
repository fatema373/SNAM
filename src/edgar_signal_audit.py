"""Measure possible historical lead time from SEC-filed agreements."""
from collections import defaultdict
import gzip
import json
import re
from urllib.parse import urlparse
import subprocess

import pandas as pd

from src import full_population as fp
from src.cma_signal_audit import OUT, normalize
from src.any_pair_loss_trial import SOURCE
from src.literature_winners import make_example

MANIFEST = 'https://bulk.pandects.org/dumps/latest.json'
SQL_FIELD = r"(NULL|'(?:\\.|[^'\\])*')"
PREFIX = re.compile(r'^\(' + ','.join([SQL_FIELD] * 6) + ',')
FIELDS = ('agreement_uuid', 'url', 'secondary_url', 'target', 'acquirer', 'filing_date')


def extract_agreements():
    manifest = json.loads(subprocess.check_output(['curl', '-fsSL', '--max-time', '20', MANIFEST]))
    assert urlparse(manifest['download_url_dev']).hostname == 'bulk.pandects.org'
    in_table, rows = False, []
    dump = 'https://bulk.pandects.org/dumps/latest.sql.gz'
    with subprocess.Popen(['curl', '-fsSL', '--max-time', '140', '--range', '0-67108863', dump],
                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as response:
        with gzip.GzipFile(fileobj=response.stdout) as sql:
            for raw in sql:
                if raw.startswith(b'LOCK TABLES `agreements`'):
                    in_table = True
                if in_table and raw.startswith(b'UNLOCK TABLES;'):
                    break
                if not in_table or not raw.startswith(b'('):
                    continue
                match = PREFIX.match(raw.decode('utf-8'))
                if not match:
                    raise ValueError('Unexpected agreement row layout')
                values = [v[1:-1].replace("\\'", "'") if v != 'NULL' else None for v in match.groups()]
                rows.append(dict(zip(FIELDS, values)))
            else:
                raise ValueError('Agreement table did not end')
        response.stdout.close()
    assert json.loads(subprocess.check_output(['curl', '-fsSL', '--max-time', '20', MANIFEST])) == manifest
    assert len(rows) > 1000 and len({r['agreement_uuid'] for r in rows}) == len(rows)
    fp.atomic_json(OUT / 'edgar_agreement_index.json', dict(manifest=manifest, agreements=rows))
    return pd.DataFrame(rows)


def audit(cases, year, frame):
    e = make_example(cases, year)
    aliases = defaultdict(list)
    for i, name in enumerate(e['names']):
        aliases[normalize(name)].append(i)
    window = frame[frame.filing_date.between(f'{year-1}-01-01', f'{year}-01-01', inclusive='left')]
    found = defaultdict(list)
    for r in window.itertuples():
        target, acquirer = aliases.get(normalize(r.target), []), aliases.get(normalize(r.acquirer), [])
        if len(target) == len(acquirer) == 1 and target != acquirer:
            a, b = sorted((target[0], acquirer[0]))
            found[a * e['n'] + b].append(r)
    matches, metrics = [], []
    linked = set(e['linked'])
    for key, agreements in found.items():
        a, b = divmod(key, e['n'])
        outcome = e['target_cases'].get(key, [])
        for row in agreements:
            matches.append(dict(year=year, task='repeat' if key in linked else 'first_time',
                                company_a=e['names'][a], company_b=e['names'][b],
                                observed=bool(outcome), case_ids='|'.join(outcome),
                                candidate_filing_date=row.filing_date, url=row.url,
                                metadata_target=row.target, metadata_acquirer=row.acquirer))
    for task in ('first_time', 'repeat'):
        keys = {key for key in found if (key in linked) == (task == 'repeat')}
        hits = len(keys & e['positive_all'])
        metrics.append(dict(year=year, task=task, agreements_in_window=len(window),
                            **fp.confusion_metrics(hits, len(keys), len(fp.positives(e, task)),
                                                   fp.candidate_count(e, task))))
    return matches, metrics


if __name__ == '__main__':
    df = extract_agreements()
    cases = pd.read_parquet(SOURCE)
    detail, result = [], []
    for year in (2014, 2015, 2019, 2020, 2024, 2025):
        rows, metrics = audit(cases, year, df)
        detail.extend(rows)
        result.extend(metrics)
        print(year, metrics, flush=True)
    pd.DataFrame(detail).to_csv(OUT / 'edgar_title_matches.csv', index=False)
    pd.DataFrame(result).to_csv(OUT / 'edgar_coverage.csv', index=False)
