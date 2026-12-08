# Benchmark protocol: our model on the papers' datasets (fixed before any result)

Written 27 November 2026, before any benchmark model was trained or scored.

## Questions

1. **Are our versions of the paper methods faithful?** We re-implement EdgeBank, the Temporal Graph Network and
   DyGFormer, run them on the papers' own datasets under the papers' own rules, and compare with the published
   scores. If they reproduce, the head-to-head results on the EU merger data cannot be blamed on weakened baselines.
2. **Does our model still win on their data?** We run the Partner-Choice Temporal Graph Neural Network on the same
   datasets under the same rules. A loss is reported as a loss.
3. **German legal citations (Wendlinger et al. 2025).** The same question on the OLD201k citation graph, under the
   Wendlinger et al. protocol. This part has its own section below.

## Datasets and source

| Dataset | Source | Events | Nodes | Kind |
|---|---|---:|---:|---|
| Wikipedia | Zenodo 7213796 (DyGLib / Poursafaei et al. processed files) | 157,474 | 9,227 | user–page edits, 172 edge features |
| Reddit | same | 672,447 | 10,984 | user–subreddit posts, 172 edge features |
| LastFM | same | 1,293,103 | 1,980 | user–song plays, no features |
| UN Trade | same | 507,497 | 255 | country–country trade, yearly, 1 edge feature |
| UN Vote | same | 1,035,742 | 201 | country–country votes, yearly, 1 edge feature |

USAir97 (Zhou et al. 2009) has no time stamps, so a temporal model does not apply. Twitter (Rossi et al.), the
Kondo et al. corpus and the Mones et al. data are not public.

## DyGLib protocol (Yu et al. 2023), followed as published

- **Split:** time stamps at the 70% and 85% quantiles give train / validation / test. Training edges exclude 10% of
  nodes held out as new nodes (Python `random.seed(2020)`), exactly as in DyGLib.
- **Setting:** transductive (DyGLib Table 1). The inductive setting is not run.
- **Batches:** 200 events in time order. Each event is scored with information from earlier batches only.
- **Negatives at evaluation (one per positive event):**
  - *random*: the destination is replaced by a uniformly random destination (validation seed 0, test seed 2);
  - *historical*: a pair seen before the batch but not in it (Poursafaei et al. 2022);
  - *inductive*: a pair first seen after training, before the batch, and not in it.
  All three are generated with DyGLib's sampling rules and seeds and cached, so every model sees the same negatives.
- **Metrics:** average precision and ROC-AUC computed on each batch's positives and negatives, then averaged over
  batches (DyGLib's definition). Reported ×100.
- **Training of the paper methods:** binary cross-entropy with one random negative destination per event, Adam,
  learning rate 0.0001, batch 200, DyGLib's per-dataset settings (Temporal Graph Network: memory 172, one
  graph-attention layer, 10 recent neighbours, uniform for UN Vote, dropout 0.1/0.1/0.3/0.2/0.1; DyGFormer: sequence
  length and patch size 32/1, 64/2, 512/16, 256/8, 128/4, dropout 0.1/0.2/0.1/0.0/0.2). Early stopping keeps the
  epoch where both validation average precision and ROC-AUC (random negatives) are at least their best so far.
- **Material differences from DyGLib (compute):** 3 training runs (seeds 0, 1, 2) instead of 5; at most 20 epochs
  with patience 5 (Wikipedia, UN Trade) or 10 epochs with patience 3 (Reddit, LastFM, UN Vote) instead of 100 with
  patience 20; zero-valued feature columns are not padded to 172 (padding adds only zero inputs). DyGFormer runs on
  the Apple GPU (MPS), the Temporal Graph Network on the CPU.
- **Protocol check (done before training any model):** EdgeBank, which has no training, reproduces DyGLib's published
  scores to within 0.3 points on every dataset checked. This required one detail not in the paper: for the test
  split, inductive negatives exclude pairs seen before the end of validation (not only before the end of training).

## Our model on these datasets: Partner-Choice Temporal Graph Neural Network, event-stream version

The design is carried over from the EU merger model; parts that have no counterpart are stated.

- **Score:** `log p(u) + log p(v) + fit(u, v)`. `p` is a learned activity (popularity) head; `fit` is a pair network
  on pair features and the temporal graph states of `u` and `v`. The merger model's `q` term ("has a known
  partner") is dropped, because every event has a partner.
- **Temporal graph encoder:** the time line is cut into 100 equal-time slices. Each slice is a graph of that slice's
  events; a graph layer encodes each slice and a GRU carries node states over the last 10 completed slices.
- **Pair features (from events before the batch only):** number of earlier interactions of the pair in both
  directions, time since the pair last interacted, time-decayed pair count, each node's number of events, number of
  distinct partners, time since last event and time-decayed activity, and common neighbours for one-mode graphs.
- **Training:** partner choice (listwise softmax of each event's true destination against 10 random destinations),
  an activity loss, and the historical-negative penalty (softplus of historical-pair score minus true-pair score),
  weight 0, 0.5 or 1. Training uses training events only; negatives for training are drawn from training events.
- **Settings chosen on validation only**, by the rule used for the merger data: lowest mean rank of validation
  average precision under random, historical and inductive negatives. Epochs and early stopping exactly as for the
  paper methods (20 epochs / patience 5 for Wikipedia and UN Trade; 10 / 3 for Reddit, LastFM and UN Vote).
- **Visibility (added after a two-epoch smoke run on UN Trade):** our pair features use only events with a strictly
  earlier time stamp than the batch, the view DyGFormer's neighbour sampler has. In yearly data, events from earlier
  batches of the same year would otherwise reveal which pairs already traded that year. The smoke run with the looser
  view scored far above every paper method; this stricter choice can only lower our scores.
- **Matched control:** the same model without the graph encoder (pair features and activity only).
- **Seeds:** 0, 1, 2.

Published scores used for comparison: DyGLib Table 1 (transductive average precision, random / historical /
inductive negatives) and Table 12 (ROC-AUC, random negatives); Rossi et al. 2020 Table 2 (Temporal Graph Network on
Wikipedia and Reddit, random negatives).

## German legal citations: Wendlinger et al. 2025 protocol

- **Data:** the authors' Neo4j dump `2021-07-26.dump` (OSF 8d2v4, sha256 `972b988c…badbe1`), loaded into Neo4j and
  exported to edge lists. Case and Law nodes; Case–Case and Case–Law citation edges are the targets; courts become
  case attributes.
- **Split:** cases ordered by date; four cut-offs at 20%, 40%, 60% and 80% of cases. Training graph = cases before
  the cut-off. For later cases, 90% of their citation edges are held out as test positives (five random draws per
  cut-off); the remaining 10% are visible.
- **Negatives and metrics:** one uniformly random destination of the same type per positive; average precision and
  ROC-AUC per edge type, macro-averaged over Case–Case and Case–Law; mean over 4 cut-offs × 5 draws.
- **Material difference:** the published models use German text embeddings of the full decisions (Jina, 8,192-token
  chunks). Embedding 200,000 decisions is not feasible here on a CPU; our model uses graph structure, dates and court
  and law-book attributes only. The published text-only baseline (72.1 average precision) shows how much text alone
  gives.
- **Export check:** the loaded graph has exactly the published counts (201,823 cases, 50,814 laws, 1,119 courts,
  90,189 Case→Case and 971,625 Case→Law citations; `HEARING` links each case to its court). Exported with
  `results/analysis/benchmarks/legal/neo4j_export.sh`; no text is exported.
- **Draws:** the same procedure as the authors (90% of each type's new edges per draw), but our random generator, so
  the five draws are not the authors' exact edges. Every model here scores the same draws and negatives.
- **Untrained baselines (added because they cost nothing):** visible popularity (number of visible citations of the
  cited node, i.e. preferential attachment) and court-type popularity.
- **Our model (citation version), six settings:** with or without the temporal graph encoder (the feature-only
  control) × historical-negative weight 0, 0.5 or 1. Trained only on the training graph through a pseudo task built
  like the test (latest 20% of training cases, 90% of their citations hidden); one fifth of those cases are held out
  for validation (one random negative each, macro average precision). Early stopping (patience 3, at most 15
  epochs) and the choice among the six settings use this validation only. Seeds 0, 1 and 2 where time allows.
- **Disclosure:** before any training, a profiling pass on the 80% cut-off, draw 0, printed the test average
  precision of each single feature and of the two untrained baselines. No feature, setting or rule was changed
  after it.

## What is reported

For each dataset and negative type: published score, our re-implementation of each paper method (mean ± standard
deviation over runs), our model and its control, and the difference. Every run's numbers, the chosen settings and
training curves are saved under `results/analysis/benchmarks/`.
