"""Whole-identity exclusions must preserve cases and unrelated compound labels."""
import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from clean_data import clean_cases


class ParticipantIdentityTests(unittest.TestCase):
    def test_main_cleaning_keeps_verified_firm_and_compound_labels(self):
        participants = ['CVC CAPITAL PARTNERS', 'KKR',
                        'ACCEL-KKR CAPITAL PARTNERS', 'PERMIRA-KKR']
        cases = pd.DataFrame([{'case_id': 'M.1', 'date': pd.Timestamp('2026-01-01'),
                               'year': 2026, 'companies': participants}])
        cleaned, log, summary = clean_cases(cases, {}, remove_cvc_kkr=False)
        self.assertEqual(cleaned.iloc[0].companies, participants)
        self.assertFalse(log.rule.eq('R8 CVC/KKR removed').any())

    def test_main_excludes_whole_firm_identities_without_rewriting_compounds(self):
        participants = ['CVC', 'KKR', 'CVC CAPITAL PARTNERS', 'KOHLBERG KRAVIS ROBERTS',
                        'ACCEL-KKR CAPITAL PARTNERS', 'PERMIRA-KKR', 'CVCI', 'OTHER']
        cases = pd.DataFrame([{'case_id': 'M.1', 'date': pd.Timestamp('2020-01-01'),
                               'year': 2020, 'companies': participants}])
        cleaned, log, _ = clean_cases(cases, {})
        self.assertEqual(cleaned.iloc[0].companies,
                         ['ACCEL-KKR CAPITAL PARTNERS', 'PERMIRA-KKR', 'CVCI', 'OTHER'])
        self.assertEqual(len(log[log.rule == 'R8 resolved CVC/KKR exclusion']), 4)

    def test_excluded_participants_do_not_delete_the_case(self):
        cases = pd.DataFrame([{'case_id': 'M.1', 'date': pd.Timestamp('2020-01-01'),
                               'year': 2020, 'companies': ['CVC', 'KKR']}])
        cleaned, _, _ = clean_cases(cases, {})
        self.assertEqual(cleaned.case_id.tolist(), ['M.1'])
        self.assertEqual(cleaned.iloc[0].n_companies, 0)


if __name__ == '__main__':
    unittest.main()
