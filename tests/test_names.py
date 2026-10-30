"""Regression checks for legal-form slashes versus participant separators."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from names import parse_title


class TitleParsingTests(unittest.TestCase):
    def test_danish_legal_form_does_not_create_participant(self):
        self.assertEqual(parse_title('THE COCA-COLA COMPANY / CARSLBERG A/S'),
                         ['COCA-COLA', 'CARSLBERG'])
        self.assertEqual(parse_title('POSTEN AB / POST DANMARK A/S'),
                         ['POSTEN', 'POST DANMARK'])

    def test_suffix_between_real_participant_separators(self):
        self.assertEqual(parse_title('ALPHA A/S/BETA / JV'), ['ALPHA', 'BETA'])
        self.assertEqual(parse_title('alpha a/s / beta'), ['ALPHA', 'BETA'])

    def test_real_slashes_and_hyphenated_names_are_preserved(self):
        self.assertEqual(parse_title('CD&R / B&M / ACCEL-KKR CAPITAL PARTNERS'),
                         ['CD & R', 'B & M', 'ACCEL-KKR CAPITAL PARTNERS'])
        self.assertEqual(parse_title('ALPHA / BETA / GAMMA'), ['ALPHA', 'BETA', 'GAMMA'])

    def test_parenthetical_reference_slashes_do_not_create_participants(self):
        self.assertEqual(parse_title('ALPHA (SEE IV/35271) / BETA A/S'), ['ALPHA', 'BETA'])


if __name__ == '__main__':
    unittest.main()
