"""Measure historical company identifier and parent-relationship coverage."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
from itertools import combinations
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from urllib.request import urlopen
import zipfile

import pandas as pd

from src import full_population as fp
from src.any_pair_loss_trial import SOURCE
from src.cma_signal_audit import OUT, normalize
from src.literature_winners import make_example

API = 'https://goldencopy.gleif.org/api/v2/golden-copies/publishes'
LEI = 'LEI'
NAME = 'Entity.LegalName'
START = 'Relationship.StartNode.NodeID'
END = 'Relationship.EndNode.NodeID'
TYPE = 'Relationship.RelationshipType'
STATUS = 'Relationship.RelationshipStatus'
PARENTS = {'IS_DIRECTLY_CONSOLIDATED_BY', 'IS_ULTIMATELY_CONSOLIDATED_BY'}


def download(url, size, path):
    block = 12 * 1024 ** 2
    if size <= 3 * block:
        subprocess.run(['curl', '-fsSL', '--retry', '2', '--max-time', '240',
                        '-o', str(path), url], check=True)
        return
    cache = os.environ.get('GLEIF_SNAPSHOT_CACHE')
    partial = Path(cache) / 'lei2.zip' if cache else None
    available = partial.stat().st_size // block * block if partial and partial.exists() else 0

    def read_block(start):
        end = min(start + block, size) - 1
        part = (Path(cache) / path.name if cache else path).with_suffix(f'.{start:09d}')
        length = part.stat().st_size if part.exists() else 0
        if length == end - start + 1:
            return part
        tail = part.with_suffix(part.suffix + '.tail')
        code = subprocess.check_output(['curl', '-fsSL', '--retry', '2', '--max-time', '400',
                                        '--range', f'{start + length}-{end}', '--write-out', '%{http_code}',
                                        '-o', str(tail), url], text=True)
        if code != '206' or tail.stat().st_size != end - start - length + 1:
            raise ValueError(f'Unexpected contents for byte range {start + length}-{end}')
        with part.open('ab') as output, tail.open('rb') as source:
            shutil.copyfileobj(source, output)
        tail.unlink()
        return part

    with path.open('wb') as dest:
        if available:
            with partial.open('rb') as source:
                for _ in range(available // block):
                    dest.write(source.read(block))
        with ThreadPoolExecutor(max_workers=8) as pool:
            for part in pool.map(read_block, range(available, size, block)):
                with part.open('rb') as stream:
                    shutil.copyfileobj(stream, dest)
                if cache is None:
                    part.unlink()


def archive(directory, kind, publish):
    with urlopen(f'{API}/{kind}/{publish}', timeout=20) as stream:
        meta = json.load(stream)['data']['full_file']['csv']
    path = directory / f'{kind}.zip'
    download(meta['url'], meta['size'], path)
    assert path.stat().st_size == meta['size']
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    return path, dict(url=meta['url'], sha256=digest, bytes=path.stat().st_size)


def matching_entities(path, aliases):
    matches = defaultdict(set)
    with zipfile.ZipFile(path) as z:
        with z.open(next(n for n in z.namelist() if n.endswith('.csv'))) as csv:
            for frame in pd.read_csv(csv, usecols=[LEI, NAME], dtype=str, chunksize=150000):
                for identifier, name in frame[[LEI, NAME]].itertuples(index=False, name=None):
                    alias = normalize(name)
                    if alias in aliases:
                        matches[alias].add(identifier)
    return matches


def active_parents(path, companies):
    with zipfile.ZipFile(path) as z:
        with z.open(next(n for n in z.namelist() if n.endswith('.csv'))) as csv:
            rel = pd.read_csv(csv, usecols=[START, END, TYPE, STATUS], dtype=str)
    active = rel[rel[START].isin(companies) & rel[TYPE].isin(PARENTS) & rel[STATUS].eq('ACTIVE')]
    return active[[START, END, TYPE]].drop_duplicates()


def audit(year):
    cases = pd.read_parquet(SOURCE)
    e = make_example(cases, year)
    publish = f'{year-1}1231-0000'
    aliases = defaultdict(list)
    for i, name in enumerate(e['names']):
        aliases[normalize(name)].append(i)
    with TemporaryDirectory(prefix='snam-gleif-') as temp:
        lei_path, lei_meta = archive(Path(temp), 'lei2', publish)
        lei = matching_entities(lei_path, aliases)
        unique = {next(iter(ids)): aliases[alias][0] for alias, ids in lei.items()
                  if len(ids) == len(aliases[alias]) == 1}
        rr_path, rr_meta = archive(Path(temp), 'rr', publish)
        rel = active_parents(rr_path, unique)
    fp.atomic_json(OUT / f'{year}_gleif_manifest.json',
                   dict(publish=publish, legal_entities=lei_meta, relationships=rr_meta))
    pd.DataFrame([(e['names'][i], k) for k, i in unique.items()],
                 columns=['company', 'lei']).to_csv(OUT / f'{year}_gleif_entities.csv', index=False)
    rel.to_csv(OUT / f'{year}_gleif_parents.csv', index=False)
    children = defaultdict(set)
    flagged = set()
    n = e['n']
    for left, right, _ in rel.itertuples(index=False, name=None):
        a = unique[left]
        children[right].add(a)
        if right in unique and unique[right] != a:
            lo, hi = sorted([a, unique[right]])
            flagged.add(lo * n + hi)
    for nodes in children.values():
        flagged.update(a * n + b for a, b in combinations(sorted(nodes), 2))
    linked = set(e['linked'])
    matched_companies = set(unique.values())
    mapped_parent = {unique[lei] for lei in rel[START]}
    total_matches = []
    for task in ('first_time','repeat'):
        positives = fp.positives(e, task)
        keys = flagged & linked if task == 'repeat' else flagged - linked
        two_identified = sum(k // n in matched_companies and k % n in matched_companies for k in positives)
        two_with_parent = sum(k // n in mapped_parent and k % n in mapped_parent for k in positives)
        total_matches.append(dict(year=year, task=task, known_companies=n, uniquely_mapped=len(unique),
                                  mapped_with_parent=len(mapped_parent), positives=len(positives),
                                  positives_with_two_ids=two_identified,
                                  positives_with_two_parents=two_with_parent,
                                  same_group_positive=len(set(positives) & keys),
                                  same_group_candidates=len(keys)))
    metrics = pd.DataFrame(total_matches)
    metrics.to_csv(OUT / f'{year}_gleif_coverage.csv', index=False)
    print(metrics.to_string(index=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('year', type=int, choices=(2019, 2020, 2024, 2025))
    audit(parser.parse_args().year)
