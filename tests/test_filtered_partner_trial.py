import pandas as pd
from src.literature_winners import make_example


def test_known_companies_include_single_case_history_without_counting_it():
    cases = pd.DataFrame([
        {'case_id': 'a', 'date': pd.Timestamp('2000-01-01'), 'companies': ['A', 'B'], 'sector_labels_raw': []},
        {'case_id': 'b', 'date': pd.Timestamp('2000-01-01'), 'companies': ['C'], 'sector_labels_raw': []},
    ])
    filtered = cases[cases.companies.map(len) >= 2]
    result = make_example(filtered, 2001, known_cases=cases)
    assert result['names'] == ['A', 'B', 'C']
    assert result['totals'].tolist() == [1, 1, 0]


def test_removed_partner_head_leaves_pair_model_and_activity_head():
    from src.filtered_partner_trial import NoPartnerModel
    from src.final_tuned_trial import PARTNER
    model = NoPartnerModel(20, PARTNER['merged_h05'])
    assert not hasattr(model, 'propensity')
    assert model.activity is not None
    assert model.pair is not None
