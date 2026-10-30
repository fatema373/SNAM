"""Participant provenance and source precedence, using controlled EC records."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import prepare_data
from clean_data import clean_cases
import pandas as pd


class ParticipantSourceTests(unittest.TestCase):
    def load(self, metadata, case_id='M.1'):
        with tempfile.TemporaryDirectory() as directory:
            raw = Path(directory) / 'cases.json'
            raw.write_text(json.dumps({case_id: {'metadata': metadata},
                                      'AT.1': {'metadata': metadata}}))
            with patch.object(prepare_data, 'RAW_JSON', raw):
                return prepare_data.load_cases({})[0]

    def test_structured_companies_override_title_and_preserve_legal_slashes(self):
        cases = self.load({'caseTitle': ['WRONG / TITLE'],
                           'caseCompanies': ['  Alpha   Ltd / Beta A/S ', 'Gamma NV/SA', 'Alpha Ltd'],
                           'caseInitiationDate': ['2020-01-01']})
        self.assertEqual(cases.case_id.tolist(), ['M.1'])
        self.assertEqual(list(cases.iloc[0].companies), ['ALPHA', 'BETA', 'GAMMA'])
        self.assertEqual(cases.iloc[0].participant_source, 'caseCompanies')
        self.assertEqual(list(cases.iloc[0].companies_raw),
                         ['  Alpha   Ltd / Beta A/S ', 'Gamma NV/SA', 'Alpha Ltd'])

    def test_blank_structured_data_falls_back_to_slash_title_only(self):
        for value in ([], None, ['', '  ']):
            cases = self.load({'caseTitle': ['Alpha / Beta'], 'caseCompanies': value})
            self.assertEqual(list(cases.iloc[0].companies), ['ALPHA', 'BETA'])
            self.assertEqual(cases.iloc[0].participant_source, 'title_fallback')
        cases = self.load({'caseTitle': ['A SINGLE COMPANY'], 'caseCompanies': []})
        self.assertEqual(list(cases.iloc[0].companies), [])
        self.assertEqual(cases.iloc[0].participant_source, 'unavailable')

    def test_scalar_structured_name_is_supported_without_title_inference(self):
        cases = self.load({'caseTitle': ['WRONG / TITLE'], 'caseCompanies': ' Alpha Ltd '})
        self.assertEqual(list(cases.iloc[0].companies), ['ALPHA'])

    def test_structured_source_is_not_replaced_by_old_title_repair(self):
        cases = self.load({'caseTitle': ['ALBACOM (BT / BNL)'],
                           'caseCompanies': ['VERIFIED COMPANY'],
                           'caseInitiationDate': ['2020-01-01']}, case_id='M.604')
        cleaned, _, _ = clean_cases(cases, {})
        self.assertEqual(list(cleaned.iloc[0].companies), ['VERIFIED'])


if __name__ == '__main__':
    unittest.main()
