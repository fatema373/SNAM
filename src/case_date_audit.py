"""Quantify the difference between registry initiation and formal notification dates."""
from itertools import combinations
import json

import pandas as pd

from src.cma_signal_audit import OUT, normalize
from src.any_pair_loss_trial import SOURCE
from src.full_population import ROOT


def cohort(history, target):
    names = {name for row in history.companies for name in row}
    earlier = {pair for row in history.companies for pair in combinations(sorted(set(row)), 2)}
    positives = {pair for row in target.companies
                 for pair in combinations(sorted(set(row) & names), 2)}
    return names, earlier, positives


def earliest_dated_publication(record):
    parts = [record, *record.get('decisions', [])]
    days = []
    for part in parts:
        for key, items in part['metadata'].items():
            if key.endswith(('OfficialJournalPublicationsPublishedDates', 'PressReleasesPublicationDates')):
                days.extend(items)
        for attachment in part.get('caseAttachments', []) + part.get('decisionAttachments', []):
            days.extend(attachment['metadata'].get('attachmentPublicationBusinessDate', []))
    return min((pd.Timestamp(date) for date in days if date), default=pd.NaT)


def run():
    cases = pd.read_parquet(SOURCE)
    registry = json.loads((ROOT.parent / 'case-data-M.json').read_text())
    cases['earliest_dated_publication'] = cases.case_id.map(
        lambda key: earliest_dated_publication(registry[key]))
    table, lead_matches, lagged_evidence = [], [], []
    cases[['case_id', 'title', 'date', 'notification_date', 'earliest_dated_publication']].rename(
        columns={'date': 'initiation_date'}).to_csv(OUT / 'case_publication_dates.csv', index=False)
    source = json.loads((OUT / 'edgar_agreement_index.json').read_text())
    agreements = pd.DataFrame(source['agreements']).dropna(subset=['filing_date','acquirer','target'])
    for year in (2014, 2015, 2019, 2020, 2024, 2025):
        start, end = pd.Timestamp(year, 1, 1), pd.Timestamp(year + 1, 1, 1)
        initiation = cases.date < start
        notification = cases.notification_date < start
        initiation_target = cases.date.between(start, end, inclusive='left')
        notification_target = cases.notification_date.between(start, end, inclusive='left')
        cases_late = initiation & cases.notification_date.ge(start)
        row = dict(year=year, initiation_history=int(initiation.sum()),
                   prior_case_notified_at_or_after_cutoff=int(cases_late.sum()),
                   prior_case_missing_notification=int((initiation & cases.notification_date.isna()).sum()),
                   initiation_target_cases=int(initiation_target.sum()),
                   notification_target_cases=int(notification_target.sum()),
                   notification_target_case_initiated_before_cutoff=int((notification_target & initiation).sum()))
        publication = cases.earliest_dated_publication
        row['past_initiations_with_dated_publication_at_or_after_cutoff'] = int(
            (initiation & publication.ge(start)).sum())
        row['past_initiations_with_no_dated_publication_in_export'] = int(
            (initiation & publication.isna()).sum())
        for lagged in cases.loc[cases_late].itertuples():
            lagged_evidence.append(dict(year=year, case_id=lagged.case_id, title=lagged.title,
                                        initiation_date=lagged.date, notification_date=lagged.notification_date,
                                        earliest_dated_publication=lagged.earliest_dated_publication))
        init, notif = (cohort(cases[h], cases[t]) for h, t in
                                  ((initiation, initiation_target), (notification, notification_target)))
        initial_names, initial_links, _ = init
        n_names, n_links, _ = notif
        row['company_labels_in_initiation_history_only'] = len(initial_names - n_names)
        row['prior_pairs_in_initiation_history_only'] = len(initial_links - n_links)
        for label, (names, linked, pos) in zip(('initiation','notification'), (init, notif)):
            first, repeat = pos - linked, pos & linked
            row.update({label + '_known_companies': len(names), label + '_first_positives': len(first),
                        label + '_repeat_positives': len(repeat)})
        # Diagnostic overlap. Dated cross-border agreement with exact party names and a
        # formal EU notification in the target year. The notification cohort uses only
        # names in earlier formally notified cases as an availability proxy.
        names, linked, positives = notif
        unique = {}
        for name in names:
            token = normalize(name)
            unique[token] = name if token not in unique else None
        cutoff, previous = start.strftime('%Y-%m-%d'), f'{year-1}-01-01'
        window = agreements[agreements.filing_date.between(previous, cutoff, inclusive='left')]
        for entry in window.itertuples():
            a, b = unique.get(normalize(entry.target)), unique.get(normalize(entry.acquirer))
            if a is None or b is None or a == b:
                continue
            pair = tuple(sorted((a, b)))
            if pair in positives:
                sources = cases[notification_target & cases.companies.map(lambda parties: set(pair) <= set(parties))]
                lead_matches.append(dict(year=year, task='repeat' if pair in linked else 'first_time',
                                         company_a=pair[0], company_b=pair[1],
                                         filing_date=entry.filing_date, url=entry.url,
                                         case_ids='|'.join(sources.case_id),
                                         days_to_notification=(sources.notification_date.min()
                                                               - pd.Timestamp(entry.filing_date)).days))
        table.append(row)
    pd.DataFrame(table).to_csv(OUT / 'registry_date_sensitivity.csv', index=False)
    pd.DataFrame(lead_matches).to_csv(OUT / 'edgar_notification_lead_matches.csv', index=False)
    pd.DataFrame(lagged_evidence).to_csv(OUT / 'cross_cutoff_case_evidence.csv', index=False)
    print(pd.DataFrame(table).to_string(index=False))
    print(pd.DataFrame(lead_matches).to_string(index=False))


if __name__ == '__main__':
    run()
