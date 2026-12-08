## Event-stream datasets (sampled negatives, one per test event)

Mean ± standard deviation over seeds, in percent; number of seeds in brackets. Seed 0 is the earlier quick screen. Published values are the best of the nine methods in Yu et al. (2023).

| Dataset | Negatives | Classical AP | Classical ROC-AUC | Quantum AP | Quantum ROC-AUC | Best published AP |
|---|---:|---:|---:|---:|---:|---:|
| Wikipedia | random | 95.54 ± 0.13 (3) | 93.88 ± 0.18 (3) | 95.99 ± 0.27 (3) | 94.49 ± 0.41 (3) | 99.03 (DyGFormer) |
| Wikipedia | historical | 88.90 ± 0.24 (3) | 86.11 ± 0.37 (3) | 88.65 ± 0.37 (3) | 85.31 ± 0.58 (3) | 90.90 (GraphMixer) |
| Wikipedia | inductive | 84.12 ± 0.51 (3) | 77.74 ± 0.62 (3) | 84.17 ± 0.66 (3) | 77.73 ± 0.93 (3) | 88.59 (GraphMixer) |
| Reddit | random | 98.98 ± 0.03 (3) | 98.81 ± 0.05 (3) | 98.85 ± 0.10 (3) | 98.65 ± 0.15 (3) | 99.22 (DyGFormer) |
| Reddit | historical | 83.89 ± 0.89 (3) | 80.67 ± 0.75 (3) | 86.27 ± 0.66 (3) | 83.16 ± 0.74 (3) | 81.57 (DyGFormer) |
| Reddit | inductive | 87.85 ± 0.10 (3) | 81.54 ± 0.10 (3) | 88.49 ± 0.58 (3) | 81.52 ± 0.76 (3) | 91.67 (Causal Anonymous Walk Network) |
| LastFM | random | 86.35 ± 0.58 (3) | 85.02 ± 0.56 (3) | 87.57 ± 0.13 (3) | 86.09 ± 0.26 (3) | 93.00 (DyGFormer) |
| LastFM | historical | 90.00 ± 0.35 (3) | 89.87 ± 0.39 (3) | 90.20 ± 0.06 (3) | 90.02 ± 0.07 (3) | 81.57 (DyGFormer) |
| LastFM | inductive | 72.41 ± 0.91 (3) | 67.90 ± 0.57 (3) | 73.57 ± 0.21 (3) | 68.40 ± 0.13 (3) | 75.49 (EdgeBank) |
| UN Trade | random | 64.03 ± 1.29 (3) | 70.11 ± 0.59 (3) | 64.53 ± 1.66 (3) | 70.24 ± 0.81 (3) | 66.46 (DyGFormer) |
| UN Trade | historical | 93.48 ± 0.63 (3) | 93.44 ± 0.17 (3) | 92.88 ± 0.61 (3) | 93.29 ± 0.19 (3) | 81.32 (EdgeBank) |
| UN Trade | inductive | 89.20 ± 0.21 (3) | 90.02 ± 0.29 (3) | 89.13 ± 0.20 (3) | 89.91 ± 0.31 (3) | 72.97 (EdgeBank) |
| UN Vote | random | 59.74 ± 0.02 (3) | 64.93 ± 0.02 (3) | 59.77 ± 0.04 (3) | 64.92 ± 0.02 (3) | 65.72 (Temporal Graph Network) |
| UN Vote | historical | 93.41 ± 0.21 (3) | 94.84 ± 0.13 (3) | 94.14 ± 0.21 (3) | 95.51 ± 0.07 (3) | 84.89 (EdgeBank) |
| UN Vote | inductive | 80.74 ± 0.13 (3) | 86.42 ± 0.04 (3) | 80.91 ± 0.05 (3) | 86.48 ± 0.01 (3) | 67.79 (JODIE) |

## OLD201k German legal citations (four date cut-offs, five sampled test draws each)

| Model | Seeds | Macro AP | Macro ROC-AUC | AP at 20% | AP at 40% | AP at 60% | AP at 80% |
|---|---:|---:|---:|---:|---:|---:|---:|
| Classical, ours | 3 | 85.48 ± 1.33 | 85.82 ± 0.76 | 75.89 ± 4.44 | 86.03 ± 0.61 | 89.16 ± 0.12 | 90.83 ± 0.39 |
| Quantum, ours | 3 | 85.34 ± 1.51 | 85.69 ± 0.90 | 75.67 ± 4.44 | 85.90 ± 1.09 | 88.92 ± 0.43 | 90.87 ± 0.24 |
| Text-only stochastic gradient descent (published) | - | 72.1 | 72.6 | - | - | - | - |
| Graph Attention Network (published) | - | 79.6 | 81.2 | - | - | - | - |
| Graph Convolutional Network (published) | - | 80.4 | 81.7 | - | - | - | - |
| Variational Graph Autoencoder (published) | - | 82.9 | 82.7 | - | - | - | - |
| Relational Graph Convolutional Network (published) | - | 85.9 | 82.8 | - | - | - | - |
| Heterogeneous Graph Enrichment (published) | - | 88.1 | 85.9 | - | - | - | - |
