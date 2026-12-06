"""Compare fresh benchmark re-runs with the stored classical 20-feature benchmark results."""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / 'results/analysis/compact_transfer_quick'
NEW = ROOT / 'results/analysis/filtered_partner_trial/benchmark_rerun'
STREAMS = ('wikipedia', 'reddit', 'lastfm', 'UNtrade', 'UNvote')


def main():
    lines = ['| Dataset | Negatives | Earlier AP | Re-run AP | Earlier ROC-AUC | Re-run ROC-AUC |', '|---|---|---:|---:|---:|---:|']
    diffs = []
    for d in STREAMS:
        o = json.load(open(OLD / d / 'classical_seed0.json'))['test']
        n = json.load(open(NEW / d / 'classical_seed0.json'))['test']
        for s in ('random', 'historical', 'inductive'):
            diffs.append(max(abs(n[s]['ap'] - o[s]['ap']), abs(n[s]['auc'] - o[s]['auc'])))
            lines.append(f"| {d} | {s} | {o[s]['ap']:.2f} | {n[s]['ap']:.2f} | {o[s]['auc']:.2f} | {n[s]['auc']:.2f} |")
    keys = ('macro_ap', 'macro_auc', 'CC_ap', 'CC_auc', 'CL_ap', 'CL_auc', 'micro_ap', 'micro_auc')
    lines += ['', 'OLD201k, mean over five test draws (Case to Case = CC, Case to Law = CL):', '',
              '| Cutoff | Run | Macro AP | Macro ROC-AUC | CC AP | CC ROC-AUC | CL AP | CL ROC-AUC | Micro AP | Micro ROC-AUC |',
              '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    pooled = {'earlier': [], 're-run': []}
    for c in (20, 40, 60, 80):
        name = f'classical_cutoff{c}_seed0_epochs2.json'
        for label, root in (('earlier', OLD), ('re-run', NEW)):
            draws = json.load(open(root / 'OLD201k' / name))['test_draws']
            values = [np.mean([r[k] for r in draws]) for k in keys]
            pooled[label].append(values)
            lines.append(f'| {c}% | {label} | ' + ' | '.join(f'{v:.2f}' for v in values) + ' |')
    for label, rows in pooled.items():
        lines.append(f'| mean of 4 | {label} | ' + ' | '.join(f'{v:.2f}' for v in np.mean(rows, 0)) + ' |')
    lines += ['', f'Stream datasets: largest absolute difference in AP or ROC-AUC across the 15 settings {np.max(diffs):.2f} points; '
              f'mean {np.mean(diffs):.3f}.']
    text = '\n'.join(lines)
    (NEW / 'comparison.md').write_text(text + '\n')
    print(text)


if __name__ == '__main__':
    main()
