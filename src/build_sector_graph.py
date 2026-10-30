"""Build the sector-enriched merger graph and leakage-guarded sector profiles.

Run after prepare_data.py and clean_data.py, or through main.py. No document
nodes, invented company industries, or inferred corporate ownership are added.
For forecast year Y, only cases dated before January 1 of Y enter the graph.
"""
import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import networkx as nx
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / 'data' / 'processed'
OUTPUT = PROCESSED / 'sector_expansion'
LAST_COMPLETE_YEAR = 2025  # The supplied 2026 export is partial.
CODE = re.compile(r'[A-U](?:\.\d{2}(?:\.\d{1,2})?)?')
PROFILE_COLUMNS = ['company', 'sector', 'n_cases', 'first_date', 'last_date',
                   'target_year', 'as_of_date', 'recency_days', 'history_includes_partial_year']


def sector_path(code: str) -> list[str]:
    """Full code followed by its syntactic parents; do not lose leading zeros.

    Source codes mix NACE revisions. These are source-reported prefix levels,
    not a validated correspondence between revisions or official company sectors.
    """
    if not isinstance(code, str) or not CODE.fullmatch(code):
        raise ValueError(f'Unrecognized source sector code: {code!r}')
    parts = code.split('.')
    path = [code]
    if len(parts) == 3:
        if len(parts[2]) == 2:
            path.append(f'{parts[0]}.{parts[1]}.{parts[2][0]}')
        path.append(f'{parts[0]}.{parts[1]}')
    if len(parts) > 1:
        path.append(parts[0])
    return path


def sector_level(code: str) -> str:
    parts = code.split('.')
    return ('section' if len(parts) == 1 else 'division' if len(parts) == 2
            else 'group' if len(parts[2]) == 1 else 'class')


def history_cases(cases: pd.DataFrame, target_year: int | None) -> pd.DataFrame:
    dated = cases.dropna(subset=['date']).copy()
    if target_year is not None:
        dated = dated[dated.date < pd.Timestamp(int(target_year), 1, 1)]
    return dated


def sector_tables(cases: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    labels, codes, parents = {}, set(), set()
    for row in cases.itertuples():
        for label in getattr(row, 'sector_labels_raw', []):
            code, _, description = label.partition(' - ')
            labels.setdefault(code.strip(), set()).add(description.strip())
        for code in row.sectors:
            path = sector_path(code)
            codes.update(path)
            parents.update(zip(path, path[1:]))
    nodes = pd.DataFrame([{'sector': code, 'level': sector_level(code),
                           'source_descriptions': ' | '.join(sorted(labels.get(code, set()))),
                           'taxonomy_status': 'source_prefix_hierarchy_revision_unverified'}
                          for code in sorted(codes)],
                         columns=['sector', 'level', 'source_descriptions', 'taxonomy_status'])
    edges = pd.DataFrame(sorted(parents), columns=['child', 'parent'])
    return nodes, edges


def company_sector_events(cases: pd.DataFrame) -> pd.DataFrame:
    """One membership per case/company/sector, including deduplicated ancestors."""
    rows = []
    for row in cases.itertuples():
        sectors = sorted({parent for code in row.sectors for parent in sector_path(code)})
        rows.extend((row.case_id, row.date, company, sector)
                    for company in sorted(set(row.companies)) for sector in sectors)
    return pd.DataFrame(rows, columns=['case_id', 'date', 'company', 'sector']).drop_duplicates(
        ['case_id', 'company', 'sector'])


def profiles_from_events(events: pd.DataFrame, cutoff: pd.Timestamp, target_year: int | None) -> pd.DataFrame:
    history = events[events.date < cutoff]
    if history.empty:
        return pd.DataFrame(columns=PROFILE_COLUMNS)
    profiles = history.groupby(['company', 'sector'], as_index=False).agg(
        n_cases=('case_id', 'nunique'), first_date=('date', 'min'), last_date=('date', 'max'))
    profiles['target_year'] = target_year
    profiles['as_of_date'] = cutoff
    profiles['recency_days'] = (cutoff - profiles.last_date).dt.days
    profiles['history_includes_partial_year'] = bool(history.date.dt.year.max() > LAST_COMPLETE_YEAR)
    return profiles[PROFILE_COLUMNS]


def company_sector_profiles(cases: pd.DataFrame, target_year: int) -> pd.DataFrame:
    history = history_cases(cases, target_year)
    return profiles_from_events(company_sector_events(history),
                                pd.Timestamp(int(target_year), 1, 1), target_year)


def build_graph(cases: pd.DataFrame, target_year: int | None = None) -> nx.DiGraph:
    history = history_cases(cases, target_year)
    graph = nx.DiGraph(target_year=str(target_year) if target_year else 'full_period_exploration',
                       sector_semantics='participation in sector-tagged cases, not verified company industry',
                       taxonomy_status='source prefix hierarchy; mixed revisions not harmonized')
    sector_nodes, hierarchy = sector_tables(history)
    for row in sector_nodes.to_dict('records'):
        code = row.pop('sector')
        graph.add_node(f'sector:{code}', node_type='sector', name=code, **row)
    for row in hierarchy.itertuples():
        graph.add_edge(f'sector:{row.child}', f'sector:{row.parent}', relation='CHILD_OF')
    for row in history.itertuples():
        case = f'case:{row.case_id}'
        graph.add_node(case, node_type='case', name=row.case_id,
                       title=getattr(row, 'title', row.case_id), date=row.date.isoformat(),
                       year=int(row.date.year), participant_source=getattr(row, 'participant_source', 'unknown'))
        for company in sorted(set(row.companies)):
            node = f'company:{company}'
            graph.add_node(node, node_type='company', name=company)
            graph.add_edge(case, node, relation='INVOLVES_COMPANY', date=row.date.isoformat())
        for sector in sorted(set(row.sectors)):
            graph.add_edge(case, f'sector:{sector}', relation='HAS_SECTOR', date=row.date.isoformat())
        regulation = getattr(row, 'regulation', None)
        if regulation is not None and pd.notna(regulation) and str(regulation).strip():
            node = f'regulation:{regulation}'
            graph.add_node(node, node_type='regulation', name=str(regulation))
            graph.add_edge(case, node, relation='UNDER_REGULATION')
    if not history.empty:
        cutoff = (pd.Timestamp(target_year, 1, 1) if target_year else
                  history.date.max().normalize() + pd.Timedelta(days=1))
        profiles = profiles_from_events(company_sector_events(history), cutoff, target_year)
        for row in profiles.itertuples():
            graph.add_edge(f'company:{row.company}', f'sector:{row.sector}',
                           relation='OBSERVED_IN_SECTOR', n_cases=int(row.n_cases),
                           first_date=row.first_date.isoformat(), last_date=row.last_date.isoformat(),
                           as_of_date=cutoff.isoformat(), recency_days=int(row.recency_days),
                           derived=True)
    return graph


def main(target_year: int | None = None):
    cases = pd.read_parquet(PROCESSED / 'cases_clean.parquet')
    history = history_cases(cases, target_year)
    destination = OUTPUT if target_year is None else OUTPUT / f'target_{target_year}'
    destination.mkdir(parents=True, exist_ok=True)
    nodes, hierarchy = sector_tables(history)
    nodes.to_parquet(destination / 'sector_nodes.parquet', index=False)
    nodes.to_csv(destination / 'sector_nodes.csv', index=False)
    hierarchy.to_csv(destination / 'sector_hierarchy_edges.csv', index=False)
    case_sectors = pd.DataFrame([(r.case_id, r.date, code) for r in history.itertuples()
                                for code in sorted(set(r.sectors))], columns=['case_id', 'date', 'sector'])
    case_sectors.to_parquet(destination / 'case_sector_edges.parquet', index=False)
    events = company_sector_events(history)
    events.to_parquet(destination / 'company_sector_events.parquet', index=False)
    years = ([target_year] if target_year is not None else [] if history.empty else
             range(int(history.year.min()) + 1, int(history.year.max()) + 2))
    frames = [profiles_from_events(events, pd.Timestamp(year, 1, 1), year) for year in years]
    profiles = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=PROFILE_COLUMNS)
    profiles.to_parquet(destination / 'company_sector_history.parquet', index=False)
    latest = profiles[profiles.target_year == profiles.target_year.max()]
    latest.to_csv(destination / 'company_sector_profiles_latest.csv', index=False)
    graph = build_graph(history, target_year)
    nx.write_graphml(graph, destination / 'extended_network.graphml')
    node_rows = [{'id': node, **attrs} for node, attrs in graph.nodes(data=True)]
    edge_rows = [{'source': u, 'target': v, **attrs} for u, v, attrs in graph.edges(data=True)]
    node_table = pd.DataFrame(node_rows) if node_rows else pd.DataFrame(columns=['id', 'node_type', 'name'])
    edge_table = pd.DataFrame(edge_rows) if edge_rows else pd.DataFrame(columns=['source', 'target', 'relation'])
    node_table.to_csv(destination / 'graph_nodes.csv', index=False)
    edge_table.to_csv(destination / 'graph_edges.csv', index=False)
    dependencies = [ROOT / 'data/raw/case-data-M.json', PROCESSED / 'cases_clean.parquet',
                    ROOT / 'config/excluded_participants.csv', ROOT / 'config/aliases.csv',
                    ROOT / 'config/cleaning_aliases.csv', ROOT / 'src/names.py',
                    ROOT / 'src/prepare_data.py', ROOT / 'src/clean_data.py', ROOT / 'src/build_sector_graph.py']
    manifest = {'target_year': target_year, 'cases': len(history),
                'participant_sources': history.participant_source.value_counts().to_dict(),
                'node_types': dict(Counter(a['node_type'] for _, a in graph.nodes(data=True))),
                'edge_types': dict(Counter(a['relation'] for _, _, a in graph.edges(data=True))),
                'profile_rows': len(profiles), 'last_complete_year': LAST_COMPLETE_YEAR,
                'policy': 'M. only; caseCompanies first; slash-title fallback; whole-identity CVC/KKR exclusion',
                'taxonomy': 'Source prefix hierarchy only; NACE revisions are not harmonized.',
                'temporal_limit': 'Event-date cutoff enforced; historical metadata availability and identity mappings unverified.',
                'models': 'Existing model outputs and fitted weights predate this dataset and must be rerun before comparison.',
                'sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in dependencies}}
    (destination / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    report = '\n'.join([
        '# Sector graph expansion', '', f'- Cases: {len(history):,}',
        f'- Node types: {manifest["node_types"]}', f'- Relationships: {manifest["edge_types"]}',
        f'- Historical company-sector profile rows: {len(profiles):,}',
        '- A profile for target year Y uses only case dates strictly before January 1 of Y.',
        '- Frequency counts distinct cases, deduplicating shared sector ancestors within each case.',
        '- Recency is days from the latest historical case to the cutoff.',
        '- OBSERVED_IN_SECTOR is a derived participation profile, not a verified company industry.',
        '- Prefix hierarchy preserves source codes and zeros. Mixed NACE revisions need a separate verified crosswalk.',
        '- 2026 is partial. Profiles using 2026 history carry history_includes_partial_year=True.',
        '- Full-period GraphML and CSVs are exploratory; use --target-year for a historical graph.',
        '- Existing training notebooks do not automatically consume the new edges; training integration is a later experiment.',
        '- Existing fitted weights, metrics and visualizations describe the previous dataset.', '',
        f'Outputs: {destination.relative_to(ROOT)}', ''])
    (destination / 'README.md').write_text(report)
    reports = ROOT / 'results/reports'
    reports.mkdir(parents=True, exist_ok=True)
    if target_year is None:
        (reports / 'sector_expansion_report.md').write_text(report)
    print(report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target-year', type=int, help='Build a graph using only earlier cases')
    main(parser.parse_args().target_year)
