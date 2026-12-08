import pandas as pd
import torch

from src import proposed_architecture as pa
from src.final_tuned_trial import PARTNER


def graphs():
    cases = pd.DataFrame([
        {'case_id': 'a', 'date': pd.Timestamp('2004-02-01'), 'companies': ['A', 'B'],
         'sectors': ['G.46.1'], 'sector_labels_raw': ['G.46 - Wholesale'], 'regulation': 'Council Regulation 4064/89'},
        {'case_id': 'b', 'date': pd.Timestamp('2004-08-01'), 'companies': ['B', 'C'],
         'sectors': ['C.10.1'], 'sector_labels_raw': ['C.10 - Food'], 'regulation': 'Council Regulation 139/2004'},
    ])
    return [pa.annual_graph_with_legal_basis(cases, ['A', 'B', 'C', 'D'], 2004)]


def test_each_case_links_to_its_recorded_regulation():
    g = graphs()[0]
    assert g['legal_nodes'] == ['Council Regulation 139/2004', 'Council Regulation 4064/89']
    assert g['case_legal'].to_dense().tolist() == [[0.0, 1.0], [1.0, 0.0]]


def test_both_encoders_use_the_legal_basis_node_and_have_no_partner_head():
    for model_class in (pa.ClassicalModel, pa.QuantumModel):
        torch.manual_seed(0)
        model = model_class(20, PARTNER['merged_h05'])
        assert not hasattr(model, 'propensity')
        g = graphs()
        state = model.encoder(g)
        changed = model.encoder([g[0] | {'legal_x': g[0]['legal_x'] + 1}])
        assert not torch.allclose(state, changed)
        assert torch.count_nonzero(state[3]) == 0  # a company with no case keeps a zero state


def test_ablation_and_control_have_no_legal_basis_layers():
    quantum = pa.QuantumModelWithoutLegalBasis(20, PARTNER['merged_h05'])
    assert not hasattr(quantum.encoder, 'legal_input')
    control = pa.base.NoPartnerModel(20, PARTNER['control_h05'])
    assert control.encoder is None and control.activity is None and not hasattr(control, 'propensity')
