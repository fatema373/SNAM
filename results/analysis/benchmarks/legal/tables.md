| Model | Macro AP | Macro ROC-AUC | Case→Case AP | Case→Law AP | Runs (cut-offs × draws × seeds) |
|---|---:|---:|---:|---:|---:|
| Validation-selected among all six settings of our model (protocol headline) | 86.6 | 86.7 | 76.5 | 96.7 | 60 |
| Partner-Choice Temporal Graph Neural Network (ours, citation version) | 85.2 | 85.5 | 74.2 | 96.2 | 60 |
| Same model without the temporal graph encoder (control) | 88.0 | 87.1 | 78.3 | 97.7 | 60 |
| Visible popularity (untrained, preferential attachment) | 83.8 | 84.2 | 70.2 | 97.5 | 60 |
| Court-type popularity (untrained) | 83.8 | 84.2 | 70.3 | 97.4 | 60 |
| Heterogeneous Graph Enrichment (published) | 88.1 | 85.9 | 78.2 | 98.0 | 20 |
| Relational Graph Convolutional Network (published) | 85.9 | 82.8 | n/a | n/a | 20 |
| Variational Graph Autoencoder (published) | 82.9 | 82.7 | n/a | n/a | 20 |
| Graph Convolutional Network (published) | 80.4 | 81.7 | n/a | n/a | 20 |
| Graph Attention Network (published) | 79.6 | 81.2 | n/a | n/a | 20 |
| Text-only SGD (published) | 72.1 | 72.6 | n/a | n/a | 20 |

Macro AP by cut-off:

| family           |   0.2 |   0.4 |   0.6 |   0.8 |
|:-----------------|------:|------:|------:|------:|
| control          |  81.8 |  88.7 |  89.7 |  91.9 |
| court_popularity |  81.5 |  82.6 |  84.7 |  86.6 |
| partner          |  76.2 |  85.9 |  88.4 |  90.3 |
| popularity       |  81.5 |  82.6 |  84.7 |  86.6 |
| selected         |  76.2 |  88.7 |  89.7 |  91.9 |
