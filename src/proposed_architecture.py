"""The proposed Partner-Choice Temporal Graph Neural Network (right-hand side of the 30 November diagram).

Changes against the earlier model: only cases with at least two distinct companies, an annual
company-case-sector-legal basis graph (the legal-basis node is the recorded merger regulation) and no
partner-tendency head. Score: log(p_A) + log(p_B) + compatibility(A, B).

Variants (same filtered cases, 20 pair features, activity inputs, seeds, years, 5 epochs, losses):
  classical        the proposed model, Gated Recurrent Unit memory
  quantum          the proposed model, six-qubit memory (two layers)
  quantum_nolegal  quantum model without the legal-basis node (ablation)
  control          feature-only network: no graph and no memory
The classical model without the legal-basis node is results/analysis/filtered_partner_trial.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import HashingVectorizer
from threadpoolctl import threadpool_limits
from torch import nn
from torch.nn import functional as F

from src import filtered_partner_prepare as preparation, filtered_partner_trial as base
from src import pmp_activity as pa, quantum_temporal as quantum, temporal_residual as tr
from src.literature_winners import sparse_tensor

compact = base.compact
ft, fm, fp = compact.ft, compact.fm, compact.fp
N_QUBITS, LAYERS = 6, 2
# Ahmad removed the legal-basis node on 6 December 2026 (quantum_nolegal is now the requested quantum model; the
# classical one is results/analysis/filtered_partner_trial) and stopped the feature-only runs.
STOPPED = ('classical', 'quantum', 'control')
NAMES = dict(
    classical='Proposed classical Partner-Choice Temporal Graph Neural Network',
    quantum='Proposed quantum Partner-Choice Temporal Graph Neural Network',
    quantum_nolegal='Quantum Partner-Choice Temporal Graph Neural Network, multi-company cases, no partner-tendency head',
    control='Feature-only Neural Network',
)
_annual_graph = tr.annual_graph


def annual_graph_with_legal_basis(cases, names, year):
    """The usual annual graph plus one node per regulation recorded on that year's cases."""
    graph = _annual_graph(cases, names, year)
    regulation = cases.drop_duplicates('case_id').set_index('case_id').regulation
    values = [regulation.loc[c] for c in graph['case_ids']]
    nodes = sorted({v for v in values if isinstance(v, str) and v})
    index = {v: i for i, v in enumerate(nodes)}
    edges = [(j, index[v]) for j, v in enumerate(values) if v in index]
    rows, cols = (np.array([e[k] for e in edges], dtype=int) for k in (0, 1))
    incidence = csr_matrix((np.ones(len(edges)), (rows, cols)), shape=(len(values), len(nodes)))
    x = np.zeros((len(nodes), tr.NODE_INPUTS), dtype=np.float32)
    if nodes:
        text = HashingVectorizer(n_features=8, alternate_sign=False, ngram_range=(1, 2), norm='l2')
        x[:, :8] = text.transform(nodes).toarray()
        x[:, 8] = np.log1p(np.asarray(incidence.sum(axis=0)).ravel()) / 5
        x[:, 9] = 1
    graph.update(legal_x=torch.from_numpy(x), case_legal=tr.mean_sparse(incidence),
                 legal_case=tr.mean_sparse(incidence.T.tocsr()), legal_nodes=nodes)
    return graph


class LegalBasisEncoder(tr.TemporalCaseEncoder):
    def __init__(self, hidden=32):
        super().__init__(hidden, True)
        self.legal_input = nn.Linear(tr.NODE_INPUTS, hidden)
        self.case_to_legal, self.legal_to_case = nn.Linear(hidden, hidden), nn.Linear(hidden, hidden)

    def forward(self, graphs):
        n = len(graphs[0]['company_x'])
        active = torch.where(torch.stack([g['company_x'][:, -1] > 0 for g in graphs]).any(0))[0]
        state = graphs[0]['company_x'].new_zeros((len(active), self.hidden))
        for g in graphs:
            company = F.relu(self.company_input(g['company_x'][active]))
            all_company = company.new_zeros((n, self.hidden))
            all_company[active] = company
            case = F.relu(self.case_input(g['case_x']) +
                          self.company_to_case(torch.sparse.mm(g['case_company'], all_company)))
            sector = F.relu(self.sector_input(g['sector_x']) +
                            self.case_to_sector(torch.sparse.mm(g['sector_case'], case)))
            legal = F.relu(self.legal_input(g['legal_x']) +
                           self.case_to_legal(torch.sparse.mm(g['legal_case'], case)))
            case = F.relu(case + self.sector_to_case(torch.sparse.mm(g['case_sector'], sector)) +
                          self.legal_to_case(torch.sparse.mm(g['case_legal'], legal)))
            company = F.relu(company + self.case_to_company(torch.sparse.mm(g['company_case'], case)[active]))
            state = self.recurrent(company, state)
        result = state.new_zeros((n, self.hidden))
        result[active] = state
        return result


class LegalBasisQuantumEncoder(quantum.HybridCaseEncoder):
    def __init__(self, hidden=16, n_qubits=N_QUBITS, layers=LAYERS):
        super().__init__('quantum', hidden, n_qubits, layers)
        self.legal_input = nn.Linear(tr.NODE_INPUTS, hidden)
        self.case_to_legal, self.legal_to_case = nn.Linear(hidden, hidden), nn.Linear(hidden, hidden)

    def messages(self, g, active, n):
        company = F.relu(self.company_input(g['company_x'][active]))
        all_company = company.new_zeros((n, self.hidden))
        all_company[active] = company
        case = F.relu(self.case_input(g['case_x']) +
                      self.company_to_case(torch.sparse.mm(g['case_company'], all_company)))
        sector = F.relu(self.sector_input(g['sector_x']) +
                        self.case_to_sector(torch.sparse.mm(g['sector_case'], case)))
        legal = F.relu(self.legal_input(g['legal_x']) +
                       self.case_to_legal(torch.sparse.mm(g['legal_case'], case)))
        case = F.relu(case + self.sector_to_case(torch.sparse.mm(g['case_sector'], sector)) +
                      self.legal_to_case(torch.sparse.mm(g['case_legal'], legal)))
        return F.relu(company + self.case_to_company(torch.sparse.mm(g['company_case'], case)[active]))


class ClassicalModel(base.NoPartnerModel):
    def __init__(self, width, cfg):
        super().__init__(width, cfg)
        self.encoder = LegalBasisEncoder(cfg['hidden'])


class QuantumModel(base.NoPartnerModel):
    encoder_class = LegalBasisQuantumEncoder

    def __init__(self, width, cfg):
        nn.Module.__init__(self)
        hidden = cfg['hidden']
        self.ready_dim, self.history = 0, None
        self.encoder = self.encoder_class()
        state_width = self.encoder.out_dim
        self.pair = nn.Sequential(nn.Linear(width + 2 * state_width, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.activity = nn.Sequential(nn.Linear(state_width, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.activity[-1].weight)
        nn.init.zeros_(self.activity[-1].bias)


class QuantumModelWithoutLegalBasis(QuantumModel):
    @staticmethod
    def encoder_class():
        return quantum.HybridCaseEncoder('quantum', 16, N_QUBITS, LAYERS)


MODELS = dict(classical=ClassicalModel, quantum=QuantumModel, quantum_nolegal=QuantumModelWithoutLegalBasis,
              control=base.NoPartnerModel)


def make_scorer(data, evidence, fitted, year):
    """Score keys for one forecast year; handles models with and without a temporal graph encoder."""
    e, v, store, logits = data.year(year)
    n = e['n']
    activity = torch.from_numpy(logits.astype(np.float32))
    ready = torch.from_numpy(evidence.company(year))
    model = fitted['model']
    with torch.no_grad():
        h = None if model.encoder is None else model.encoder(data.graphs(year, fm.window_for(year, 'full')))
        logp = F.logsigmoid(model.activity_logit(activity, h, ready)).double().numpy()

    @torch.no_grad()
    def score(keys):
        a, b = keys // n, keys % n
        features = compact.select_features(20, data.features(e, v, store, logits, keys))
        features = (torch.from_numpy(features) - fitted['mean']) / fitted['scale']
        compatibility = model.compatibility(features, torch.from_numpy(a), torch.from_numpy(b), h).double().numpy()
        return {20: logp[a] + logp[b] + compatibility}
    return score


def run(variant, year, seed, out, epochs=5):
    started = time.monotonic()

    def log(*values):
        print(variant, year, seed, round(time.monotonic() - started, 1), *values, flush=True)

    if variant in ('classical', 'quantum'):
        tr.annual_graph = annual_graph_with_legal_basis
    compact.apl.SOURCE = preparation.FILTERED
    compact.apl.CACHE = preparation.WORK / 'features'
    pa.CACHE = preparation.WORK / 'activity'
    data = compact.gb.BoostData(compact.apl.Data())
    validation_year = year - 1
    activity, activity_validation = compact.choose_activity(data, validation_year)
    data.use_activity(activity, seed)
    stream = fm.Stream(data.cases, data.examples[2025]['names'])
    evidence = ft.Evidence(data, stream)
    years = tuple(range(fm.FIRST_TARGET, validation_year))
    config = 'control_h05' if variant == 'control' else 'merged_h05'
    fit = base.fit_without_partner_head(
        data, evidence, config, years, seed, epochs, view=compact.FeatureView(data, evidence, 20),
        log_epoch=lambda epoch, loss: log('epoch', epoch, 'loss', round(loss, 4)), model_class=MODELS[variant])
    torch.save(dict(weights=fit['model'].state_dict(), mean=fit['mean'], scale=fit['scale']),
               out / f'{variant}_{year}_seed{seed}.pt')

    def evaluate(target, thresholds=None):
        log('scoring', target)
        curves, rows, extra, _ = fm.evaluate(data.examples[target], make_scorer(data, evidence, fit, target),
                                             thresholds, log=lambda *a: None)
        # Keep the combined any-connection measures only.
        combined = {k: v for k, v in extra[20].items() if 'first_time' not in k and 'repeat' not in k}
        return curves[20]['any'], rows[20]['any'] | combined

    validation_curve, validation = evaluate(validation_year)
    threshold = fp.best_threshold(validation_curve)['threshold']
    log('validation threshold', threshold)
    test_curve, test = evaluate(year, {20: dict.fromkeys(('any',) + compact.TASKS, threshold)})
    graph = data.graphs(year, fm.window_for(year, 'full'))[-1] if variant in ('classical', 'quantum') else None
    fp.atomic_json(out / f'{variant}_{year}_seed{seed}.json', dict(
        model=NAMES[variant], variant=variant, seed=seed, epochs=epochs, test_year=year,
        validation_year=validation_year, training_target_years=[years[0], years[-1]],
        input_sha256=data.base.source_sha256, activity=activity, activity_validation_ap=activity_validation,
        config=fit['cfg'], parameters=sum(p.numel() for p in fit['model'].parameters()),
        legal_basis_nodes_last_history_year=None if graph is None else graph['legal_nodes'],
        training_loss=fit['loss'], validation=validation, test=test,
        validation_precision_recall=validation_curve, test_precision_recall=test_curve,
        seconds=round(time.monotonic() - started, 1)))
    log('done', 'average precision', test['average_precision'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant', choices=tuple(NAMES), required=True)
    parser.add_argument('--year', type=int, choices=(2015, 2020, 2025), required=True)
    parser.add_argument('--seed', type=int, choices=(42, 43, 44), required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.variant in STOPPED:
        print(args.variant, args.year, args.seed, 'not run: stopped on request', flush=True)
        return
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        run(args.variant, args.year, args.seed, args.out)


if __name__ == '__main__':
    main()
