# Literature model comparison implementation plan

Goal: implement and run the two winners discussed in chat on the existing cleaned merger data, with honest within-data comparisons.

Architecture: Graph Convolutional Network with historical sector-description text and patched Dynamic Graph Transformer with four channels (node, event, time, neighbor co-occurrence). Both are compact paper-informed adaptations to annual company-pair forecasting, not reproductions of the original legal/event benchmarks. Preserve all existing experiments.

Protocol: historical information strictly before each annual origin; known companies only; all pairs active within three years plus historical pairs; excluded positives count as recall misses. Train on annual examples from 2005, development targets through 2019, validation 2020–2022, final targets through 2022, test 2023–2025. Fixed hyperparameters; three test seeds. Report any-pair and first-time ranking separately. No future texts, relationships, sector labels, vocabulary fitting, or identity embeddings. Historical word hashing avoids future vocabulary leakage. Include matched Logistic Regression. Existing test years have been reused: results exploratory.

Files: src/literature_winners.py owns historical examples, neural architectures, fitting, evaluation, artifacts; tests/test_literature_winners.py covers leakage, symmetry, padding, graph/co-occurrence dependence and gradients; results/analysis/literature_winners contains the manifest, checkpoints, losses, metrics, predictions and report.

- [x] Write tests and observe failures for missing implementation.
- [x] Implement historical examples, real graph convolution and patched pair-conditioned transformer; verify tests.
- [x] Run development fits and validation, freeze selections/settings, run final fits and three-seed test evaluation.
- [x] Verify full suite, exported results, checkpoint reload and data hashes; write full-name result report.

Review focus: same-cutoff events must not enter history; future-only identities/text cannot affect inputs; unordered scores must be symmetric; padding cannot masquerade as a neighbor; all candidates in the declared pool must be scored and outside positives retained in recall denominators.

Independent review: no temporal leakage, denominator, symmetry or average-precision flaw found in the first-run implementation. Important finding: guard changed-data/settings resume and paired metric/prediction completeness. Both were fixed with failing-then-passing regression tests. Full suite: 71 passing tests.

Completed: 72 metric rows and 7,200 prediction rows; all nine final saved models reproduced their 2025 scores within 0.00001; input hash unchanged. Any-pair mean correct/300: Logistic Regression 18, Graph Convolutional Network 9.67, Dynamic Graph Transformer 9. First-time-only: 3, 3, 1.67 respectively. Report, source-linked correct predictions and visually checked chart saved under results/analysis/literature_winners. No test-based retuning or original-data edits were performed.
