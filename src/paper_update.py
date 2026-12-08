"""Write an updated copy of the paper draft with the new architecture's results. The original draft is not modified.

Merger numbers are typed from results/analysis/proposed_architecture/merger_tables.md and checked against the run files
below; public-benchmark tables are read from the summary CSV files.
"""
import csv
import json
import shutil
from pathlib import Path

import numpy as np

from src import proposed_architecture_report as pr

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT.parent / 'ICIS2026_Conference_Paper_Template'
RESULTS = ROOT / 'results/analysis/proposed_architecture'
CLASSICAL_NAME = 'Classical Partner-Choice Temporal Graph Neural Network'
QUANTUM_NAME = 'Quantum Partner-Choice Temporal Graph Neural Network'


def check_numbers():
    """Fail loudly if a typed headline number no longer matches the saved runs."""
    expected = {pr.CLASSICAL: (0.00983, 3.27, 2.11, 0.0254, 9.0, 275.0),
                pr.QUANTUM: (0.00936, 3.45, 2.50, 0.0288, 10.7, 302.3),
                pr.EARLIER_CONTROL: (0.00909, 3.07, 2.58, 0.0280, 11.0, 345.7),
                pr.EARLIER_CLASSICAL: (0.00975, 2.95, 2.50, 0.0268, 10.7, 353.7),
                pr.EARLIER_QUANTUM: (0.00925, 3.35, 2.58, 0.0291, 11.0, 318.3)}
    for model, want in expected.items():
        s = pr.summary(model, pr.load(model))
        got = (round(s[1], 5), round(100 * s[6], 2), round(100 * s[7], 2), round(s[8], 4), round(s[9], 1), round(s[10], 1))
        assert np.allclose(got, want, atol=1e-9), (model, got, want)
    a, b = pr.load(pr.CLASSICAL), pr.load(pr.QUANTUM)
    d = [a[k]['test']['average_precision'] - b[k]['test']['average_precision'] for k in a]
    assert sum(x > 0 for x in d) == 4 and round(float(np.mean(d)), 5) == 0.00047, d


def between(text, start, end, new):
    """Replace everything from ``start`` up to (not including) ``end``."""
    a, b = text.index(start), text.index(end)
    assert a < b
    return text[:a] + new + text[b:]


def swap(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


def public_section():
    rows = list(csv.DictReader(open(RESULTS / 'event_stream_summary.csv')))
    legal = list(csv.DictReader(open(RESULTS / 'old201k_summary.csv')))
    seeds = {int(r[k].rsplit('(', 1)[1].rstrip(')')) for r in rows for k in ('Classical AP', 'Quantum AP')}
    assert seeds == {3}, f'event-stream runs incomplete: {seeds}'
    assert {r['Seeds'] for r in legal if r['Model'].endswith('ours')} == {'3'}, 'OLD201k runs incomplete'
    value = lambda text: text.rsplit(' (', 1)[0].replace('±', r'$\pm$')
    number = lambda text: float(text.split()[0])
    wins = {m: {n: 0 for n in ('random', 'historical', 'inductive')} for m in ('Classical', 'Quantum')}
    body = []
    for r in rows:
        best, source = r['Best published AP'].split(' (', 1)
        for m in wins:
            wins[m][r['Negatives']] += number(r[f'{m} AP']) > float(best)
        body.append(f"{r['Dataset']} & {r['Negatives']} & {value(r['Classical AP'])} & {value(r['Quantum AP'])} & "
                    f"{best} ({source.rstrip(')')}) \\\\")
    sentence = '; '.join(
        f"with {n} negatives the classical model exceeds the best published value on {wins['Classical'][n]} of 5 "
        f"datasets and the quantum model on {wins['Quantum'][n]} of 5" for n in ('random', 'historical', 'inductive'))
    legal_body = []
    for r in sorted(legal, key=lambda r: -number(r['Macro AP'])):
        name = r['Model'].replace('Classical, ours', CLASSICAL_NAME).replace('Quantum, ours', QUANTUM_NAME)
        legal_body.append(f"{name.replace(' (published)', '')} & {value(r['Macro AP'])} & {value(r['Macro ROC-AUC'])} \\\\")
    ours = {r['Model']: r for r in legal if r['Model'].endswith('ours')}
    return (r"""\subsection{Public Benchmarks}

We also run adapted versions of both models on five public event streams (Wikipedia, Reddit, LastFM, UN Trade and UN Vote), using the chronological split and negative samplers of Yu et al.\ (2023) and Poursafaei et al.\ (2022), and on the OLD201k German legal citation graph under the protocol of Wendlinger et al.\ (2025). These data have no single-participant cases or sector structure. The event-stream versions score a pair with two activity terms and a compatibility term over time-sliced event graphs. The citation version uses one popularity term for the cited item and a compatibility term. Neither has a partner-tendency term. Each model uses 20 inputs defined from the history of the dataset. Event-stream runs use at most three epochs and citation runs two, with three seeds. These evaluations use one sampled negative per positive and are not comparable with the full-population merger results. Published values come from the original papers and were not rerun for these tables.

\begin{table}[htbp]
\centering
\footnotesize
\begin{tabularx}{\linewidth}{@{}llrrX@{}}
\toprule
Dataset & Negatives & Classical & Quantum & Best published \\
\midrule
""" + '\n'.join(body) + r"""
\bottomrule
\end{tabularx}
\caption{Average precision (\%) on the public event streams, mean and standard deviation over three seeds. The last column gives the highest of the nine values in Yu et al.\ (2023).}
\label{tab:streams}
\end{table}

In Table~\ref{tab:streams}, """ + sentence + r""".

\begin{table}[htbp]
\centering
\begin{tabularx}{\linewidth}{@{}Xrr@{}}
\toprule
Model & Macro AP (\%) & Macro ROC-AUC (\%) \\
\midrule
""" + '\n'.join(legal_body) + r"""
\bottomrule
\end{tabularx}
\caption{OLD201k results over four date cutoffs and five test draws each. Our rows average three seeds; the other rows are published values from Wendlinger et al.\ (2025), whose models also use decision text.}
\label{tab:legal}
\end{table}

On OLD201k the classical model reaches macro average precision of """ + ours['Classical, ours']['Macro AP'].split()[0] +
            r"""\% and the quantum model """ + ours['Quantum, ours']['Macro AP'].split()[0] +
            r"""\% (Table~\ref{tab:legal}), below the published Heterogeneous Graph Enrichment value of 88.1\%.

""")


ABSTRACT = r"""% Abstract for the submission form
% We investigate whether public merger-case histories can help corporate development
% analysts rank company pairs for follow-up. We predict next-year joint participation
% in European Commission merger cases, scoring every pair of historically known
% companies. Across 2015, 2020 and 2025, the classical and simulated quantum
% Partner-Choice Temporal Graph Neural Networks reach mean average precision of
% 0.00983 and 0.00936, respectively, against at most 0.00200 for three temporal
% link prediction methods from the literature in our implementations. The
% classical model ranks better than the quantum model in four of nine paired
% runs, and the quantum model has higher pooled precision, recall and F1 at
% validation-selected cutoffs. Both recover few of the observed links. The
% forecasts are exploratory. The results support further study of case-history
% screening and show how ranking gains can coexist with low precision and recall.
%
% Impact statement for the submission form
% Public merger-case histories can help analysts decide which company pairs to
% investigate. The evaluation shows the workload and coverage associated with
% that use. At the tested cutoffs, both graph models produce many more false
% alerts than correct ones and miss most observed links.
%
% Keywords: corporate development; merger control; temporal link prediction;
% decision support; quantum machine learning.
%
% Local evidence: SNAM/results/analysis/proposed_architecture (merger_tables.md,
% all_results/) and SNAM/results/analysis/filtered_partner_trial (classical runs).
% The model input (cases with at least two companies) has SHA-256
% b92445ccca173d54d453402e5989c7861582ae3fe56a8c6cd56bd1a1cd7f9e33.
% Drafting disclosure for author review: OpenAI Codex and Anthropic Claude
% assisted with code, experiments, organizing saved results, literature lookup,
% and LaTeX preparation. Confirm the venue's disclosure requirements.

"""

INTRO_END = r"""We train each model with one target, any next-year connection, and evaluate one ranking over all eligible pairs. The three forecast years contain 426 observed links among 204.6 million eligible pair-years. The classical model has the higher mean average precision but ranks better than the quantum model in only four of nine forecast--seed comparisons, and the quantum model has the higher pooled F1 at its validation-selected thresholds. This difference matters for the business use case. A higher average ranking score does not necessarily give an analyst better alerts.

"""

MODELS = r"""The partner-choice models combine two questions. Is each company likely to be active in a merger case, and does their history make a joint case more plausible? Let \(p_i\) denote the activity output for company \(i\) and \(g(i,j)\) the learned compatibility score for the pair. We score the pair by
\[
  s(i,j)=\log p_i+\log p_j+g(i,j).
\]
The score is symmetric in the two companies. We use it for ranking and thresholding. We do not interpret it as a calibrated probability of a deal.

\subsection{Classical and Quantum Temporal Graph Models}

"""

TRAINING = r"""\subsection{Training Objectives}

The models learn from cases with at least two distinct companies. We remove the 195 single-company cases from the graphs, features, activity inputs and training rows; companies seen only in those cases remain eligible at prediction time, so the scored pairs do not change. For both graph models, a listwise loss ranks each company's observed partners above the alternatives among companies active in the training year. A binary loss supervises company activity. An additional pairwise loss compares positive pairs with sampled negative pairs, including historical negatives. We weight this loss by 0.5. The two graph models use full history beginning in 1990, train for five epochs with AdamW at a learning rate of 0.003 and weight decay of 0.001, and use seeds 42, 43, and 44. An earlier version of both models also trained a second company output, a partner-tendency term, on all cases. We removed it together with the single-company cases, and report the earlier results for comparison.

"""

EVALUATION_OLD = r"""We keep that threshold fixed for the forecast year and use it for the first-time and repeated slices."""

RESULTS_SECTION = r"""\section{Results}

\subsection{Ranking and Alerts over All Eligible Pairs}

\begin{table}[htbp]
\centering
\begin{tabularx}{\linewidth}{@{}Xrrrrr@{}}
\toprule
Model & Mean AP & Precision & Recall & F1 & Correct / false \\
\midrule
""" + CLASSICAL_NAME + r""" & 0.00983 & 3.27\% & 2.11\% & 0.0254 & 9.0 / 275.0 \\
""" + QUANTUM_NAME + r""" & 0.00936 & 3.45\% & 2.50\% & 0.0288 & 10.7 / 302.3 \\
\addlinespace
Feature-only Neural Network (earlier setup) & 0.00909 & 3.07\% & 2.58\% & 0.0280 & 11.0 / 345.7 \\
DyGFormer (smaller implementation) & 0.00200 & 0.59\% & 3.76\% & 0.0101 & 16.0 / 2,717.3 \\
EdgeBank & 0.00080 & 0.66\% & 12.21\% & 0.0124 & 52.0 / 7,877.0 \\
Temporal Graph Network (smaller implementation) & 0.00070 & 0.44\% & 1.10\% & 0.0063 & 4.7 / 1,045.3 \\
Temporal Graph Network (DyGLib size) & 0.00054 & 0.26\% & 0.63\% & 0.0037 & 2.7 / 1,016.7 \\
\bottomrule
\end{tabularx}
\caption{Full-population average precision (AP) and pooled threshold results on the merger data. Alert counts are three-year totals averaged over seeds. The feature-only and literature rows come from earlier runs on all cases; the feature-only network also keeps the partner-tendency term.}
\label{tab:overall}
\end{table}

The classical model has the higher mean average precision, by 0.00047, but is ahead in only four of nine paired runs. The standard deviation of the three seed-level mean average precision values is 0.00141 for the classical model and 0.00133 for the quantum model, with ranges of 0.00893--0.01146 and 0.00840--0.01088. The quantum model has higher pooled precision, recall and F1 in Table~\ref{tab:overall}, with more correct alerts and more false alerts. These are descriptive differences from three seeds and three reused forecast years, and we do not treat either model as better.

Both models rank pairs far better than our implementations of the three literature methods, whose average precision is at most 0.00200. EdgeBank and DyGFormer find more links at their cutoffs, at the cost of many more false alerts. The feature-only network, which has no graph or company memory, reaches 0.00909. The classical model exceeds it in seven of nine paired runs and the quantum model in six, but the comparison also differs in the cases used and the partner-tendency term, and the feature-only network has the higher recall. We therefore do not claim that the temporal graph adds forecast value.

Compared with the earlier versions, which used all cases and the partner-tendency term, mean average precision changes from 0.00975 to 0.00983 for the classical model and from 0.00925 to 0.00936 for the quantum model. Each new version is ahead in five of nine paired runs. The simpler architecture therefore performs about the same. Across the three forecasts, the classical and quantum models miss an average of 417.0 and 415.3 eligible links, and their mean true-negative counts are 204,626,872.0 and 204,626,844.7.

\begin{figure}[htbp]
\centering
\includegraphics[width=\linewidth]{merger_precision_recall_updated.pdf}
\caption{Precision--recall curves over every eligible company pair for seed 42. Precision is on a logarithmic scale. The horizontal reference is the observed positive share.}
\label{fig:pr}
\end{figure}

\subsection{Differences across Forecast Years}

\begin{table}[htbp]
\centering
\begin{tabularx}{\linewidth}{@{}lXrrrrr@{}}
\toprule
Year & Model & AP & Precision & Recall & F1 & Correct / false \\
\midrule
2015 & """ + CLASSICAL_NAME + r""" & .00175 & .00\% & .00\% & .0000 & .0 / 7.7 \\
 & """ + QUANTUM_NAME + r""" & .00176 & .00\% & .00\% & .0000 & .0 / 7.3 \\
\addlinespace
2020 & """ + CLASSICAL_NAME + r""" & .01172 & 3.02\% & 4.29\% & .0353 & 6.0 / 193.0 \\
 & """ + QUANTUM_NAME + r""" & .01157 & 3.46\% & 4.29\% & .0382 & 6.0 / 168.3 \\
\addlinespace
2025 & """ + CLASSICAL_NAME + r""" & .01602 & 5.47\% & 1.63\% & .0234 & 3.0 / 74.3 \\
 & """ + QUANTUM_NAME + r""" & .01473 & 3.57\% & 2.54\% & .0290 & 4.7 / 126.7 \\
\bottomrule
\end{tabularx}
\caption{Yearly outcomes averaged over the three seeds. Metrics are averaged separately from counts.}
\label{tab:yearly}
\end{table}

Both models have their lowest mean average precision in 2015 and recover no link at their 2015 cutoffs (Table~\ref{tab:yearly}). In 2020 they find the same number of links and the quantum model raises fewer false alerts. In 2025 the classical model ranks better, while its cutoffs yield about 77 alerts and 3.0 correct links per seed against about 131 alerts and 4.7 correct links for the quantum model. Figure~\ref{fig:pr} shows the precision--recall trade-off for a single seed.

"""

DISCUSSION = r"""\section{Discussion}

\subsection{Implications for Case Monitoring}

The business use we examine is prioritizing research on company pairs from the merger registry. An analyst could use a high-scoring pair as a prompt to check public announcements, review sector overlap, or follow developments involving the two firms. At the cutoffs we tested, precision for both graph models is between 3\% and 4\%, and recall is below 3\%. The quantum model returns an average of about 313 alerts to find 10.7 observed links across the three years. The classical model returns about 284 to find 9.0. A team considering such a ranking would have to decide whether that level of review is worthwhile. We did not measure analyst time, downstream decisions, or transaction outcomes.

The low recall limits what the approach can do for partner discovery: most connections that occur in a forecast year are not alerted. The two memory types give similar results, and their ordering changes with the measure and the year. The relative burden of false alerts and missed links would determine how useful either ranking is in an analyst's workflow.

\subsection{Limitations}

The forecast years were reused during project development, and the change of architecture was made after earlier results on those years were known. The decision thresholds were selected on the preceding validation years. The forecast-year results are exploratory. The study covers three historical forecasts and three seeds. These comparisons do not establish statistical superiority, and a future evaluation on an untouched period could produce a different ordering. The five-epoch training budget also limits what the comparison can say about each architecture after additional tuning. The literature methods on the merger data are our implementations, trained with less compute than their published settings except where noted, and on all cases.

The registry snapshot supplies case initiation dates. The date a case was initiated and the date its metadata first became public may differ. We restrict features by initiation date, but historical public availability of all fields and name mappings remains unverified. Title parsing and normalization may merge distinct entities or split the same entity. Sector labels may combine revisions of the sector classification. In addition, the candidate rule leaves out firms that first enter the archive during the forecast year, and the cleaning rules exclude certain canonical participant labels. These decisions affect coverage and which links are observed.

The quantum circuit is simulated; the merger runs used an Apple M1 Max GPU for the statevector arithmetic. Floating-point differences across implementations and parallel runs may contribute to variation. The encoder widths and state representations differ, and neither runtime advantage nor hardware feasibility was tested. Evaluating the memory choice more directly would require comparable encoder widths and capacity, a fixed compute budget, and replication on an untouched period.

\section{Conclusion}

European Commission merger histories contain information that helps rank next-year case co-participation among companies already observed. Under the same candidate definition and 20 pair inputs, the classical and simulated quantum temporal graph models give similar results: the classical model has the higher mean average precision, and the quantum model has higher pooled precision, recall and F1 at the validation-selected cutoffs. Removing single-company cases and the partner-tendency term leaves performance about unchanged with a simpler score. Both models recover few eligible links. These findings support further evaluation of case monitoring with historical networks and define the amount of evidence still needed to establish practical decision value.

"""

THRESHOLDS_OLD = (r"""Classical Partner-Choice Temporal Graph Neural Network & 1.754 to 5.273 & 2.874 to 3.679 & 3.049 to 4.081 \\
Quantum Partner-Choice Temporal Graph Neural Network & 3.317 to 5.149 & 2.524 to 3.075 & 2.557 to 3.584 \\""")
THRESHOLDS_NEW = (r"""Classical Partner-Choice Temporal Graph Neural Network & 3.741 to 5.146 & 1.890 to 3.486 & 2.590 to 5.455 \\
Quantum Partner-Choice Temporal Graph Neural Network & 4.268 to 5.275 & 2.610 to 3.135 & 2.504 to 3.483 \\""")

WENDLINGER = (r"""Wendlinger, L., Nonn, S. A., Al Zubaer, A., \& Granitzer, M. (2025). \emph{The missing link: Joint legal citation prediction using heterogeneous graph enrichment}. arXiv. \url{https://arxiv.org/abs/2506.22165}

Yu, L.""")


def main():
    check_numbers()
    text = (PAPER / 'merger_partner_choice.tex').read_text()
    text = between(text, '% Abstract for the submission form', r'\begin{document}', ABSTRACT)
    text = between(text, 'We train jointly on first-time and repeated company pairs', r'\section{Related Work}', INTRO_END)
    # Population: one count of positives, no split by connection type.
    text = swap(text, r""" A first-time pair has no earlier joint case in the archive. A repeated pair has at least one. The two groups use one training target, one ranking, and one cutoff per fitted model.""",
                r""" Every pair uses one training target, one ranking, and one cutoff per fitted model.""")
    text = between(text, r"""\begin{tabular}{@{}lcrrrr@{}}""", r"""Table~\ref{tab:population} shows the three forecast populations.""",
                   r"""\begin{tabular}{@{}lcrrr@{}}
\toprule
Forecast & Training targets & Validation & Eligible pairs & Observed links \\
\midrule
2015 & 1998--2013 & 2014 & 38,794,836 & 102 \\
2020 & 1998--2018 & 2019 & 65,912,421 & 140 \\
2025 & 1998--2023 & 2024 & 99,920,316 & 184 \\
\bottomrule
\end{tabular}
\caption{Forecast splits and eligible positive links.}
\label{tab:population}
\end{table}

""")
    text = between(text, 'The partner-choice models combine two questions.',
                   r'The Classical Partner-Choice Temporal Graph Neural Network applies mean aggregation', MODELS)
    text = swap(text, 'The company state also supplies a partner-tendency head and a learned correction to the rolling activity logit.',
                'The company state also supplies a learned correction to the rolling activity logit.')
    text = swap(text, 'replace the classical state in the company heads and pair decoder.',
                'replace the classical state in the activity head and pair decoder.')
    text = between(text, r'\subsection{Training Objectives}', r'\section{Evaluation}', TRAINING)
    text = swap(text, EVALUATION_OLD, 'We keep that threshold fixed for the forecast year.')
    text = between(text, r'\section{Results}', r'\section{Discussion}', RESULTS_SECTION + public_section())
    text = between(text, r'\section{Discussion}', r'\section{References}', DISCUSSION)
    text = swap(text, THRESHOLDS_OLD, THRESHOLDS_NEW)
    text = swap(text, 'Yu, L.', WENDLINGER)
    lowered = text.lower()
    for word in ('first-time', 'repeated pair', 'repeated link', 'logistic regression', 'tab:slices'):
        assert word not in lowered, word
    shutil.copy(RESULTS / 'all_results/merger_precision_recall.pdf', PAPER / 'merger_precision_recall_updated.pdf')
    (PAPER / 'merger_partner_choice_updated.tex').write_text(text)
    begins, ends = text.count(r'\begin{'), text.count(r'\end{')
    print('written; environments', begins, ends, 'braces', text.count('{') - text.count('}'))


if __name__ == '__main__':
    main()
