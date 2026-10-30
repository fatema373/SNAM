# Quick multipartite graph experiment

Notebook: `notebooks/multipartite_quick_experiment.ipynb`.

## Observed results, 28 October 2026

This is a fast **2025-only exploratory comparison**, with identical examples and fixed model settings for the company-only baseline and enriched multipartite model. All candidate pairs are evaluated. The 1-year input covers 2024, and 3-year input covers 2022–2024. Each method/task/window proposes 100 pairs.

|   window | task           | method       |   hits_at_100 | precision_at_100   | recall_at_100   | average_precision   | default_threshold_accuracy   | no_link_accuracy   |
|---------:|:---------------|:-------------|--------------:|:-------------------|:----------------|:--------------------|:-----------------------------|:-------------------|
|        1 | first_time     | company_only |             0 | 0.000%             | 0.000%          | 0.025%              | 99.796918%                   | 99.999823%         |
|        1 | first_time     | multipartite |             0 | 0.000%             | 0.000%          | 0.030%              | 99.809169%                   | 99.999823%         |
|        1 | any_occurrence | company_only |             3 | 3.000%             | 1.538%          | 0.452%              | 99.806610%                   | 99.999780%         |
|        1 | any_occurrence | multipartite |             3 | 3.000%             | 1.538%          | 0.511%              | 99.812278%                   | 99.999780%         |
|        3 | first_time     | company_only |             0 | 0.000%             | 0.000%          | 0.051%              | 99.791177%                   | 99.999823%         |
|        3 | first_time     | multipartite |             0 | 0.000%             | 0.000%          | 0.103%              | 99.797762%                   | 99.999823%         |
|        3 | any_occurrence | company_only |             4 | 4.000%             | 2.051%          | 0.574%              | 99.840828%                   | 99.999780%         |
|        3 | any_occurrence | multipartite |             5 | 5.000%             | 2.564%          | 0.717%              | 99.840461%                   | 99.999780%         |

`average_precision` is full-candidate AP for 2025, not an average over several test years. Accuracy uses the raw sampled-logistic cutoff 0.5 and must be compared to the no-link baseline. It does not establish good positive prediction. The new model adds graph representation and shared-attribute features to the same company-only baseline. This is a lightweight spectral multipartite experiment, not a trained GNN and not proof that all multipartite methods succeed or fail.

### Actual heterogeneous graph sizes

|   target_year |   window |   cases |   companies |   active_companies |   sectors |   regulations |   participation_edges |   sector_edges |   regulation_edges |
|--------------:|---------:|--------:|------------:|-------------------:|----------:|--------------:|----------------------:|---------------:|-------------------:|
|          2025 |        1 |     392 |       13329 |                868 |       364 |             1 |                  1034 |            846 |                392 |
|          2025 |        3 |    1125 |       13329 |               2294 |       552 |             1 |                  3048 |           2149 |               1125 |

Company counts include all historically known candidate endpoints; active companies are those participating within the input window. Cases share a company, sector or regulation node instead of getting duplicate copies of that entity. The two saved GraphML files preserve these four node types and named relation types. The incidence matrices plus typed node dictionaries are also saved.

### Available fields and limits

- `caseLegalBasis`, `casePrimaryLaws` and `caseSecondaryLaws` have no populated values in the inspected raw export. The legal-basis-like node is explicitly the recorded regulation proxy, not a recovered legal article.
- All recent cases in these windows share the same regulation, so that relation supplies no fine-grained legal distinction between active companies. It connects cases but does not by itself identify future partners.
- The screenshot's Section is mapped to available economic sector codes, not legal sections. Earlier case-sector profiles were already tried in a different model; the new addition here is the normalized typed-incidence spectral representation and matched comparison.
- Case sectors are case attributes, not independently verified company industry data. Features exclude target/future cases, but export metadata may have been revised retrospectively.
- First-time labels and candidate endpoints use all earlier history. Features and the multipartite graph use only the requested window. There is no prediction for previously unseen companies.
- The fixed training targets are 2013–2022. Earlier full-history models trained on more targets, so they are not the matched control for this quick experiment. These outcomes have been reused; no independent generalization or significance claim is made.

### Successful predictions: new versus recurring pairs

|   window | task           | method       | previously_linked   |   predictions |   hits |
|---------:|:---------------|:-------------|:--------------------|--------------:|-------:|
|        1 | any_occurrence | company_only | False               |             2 |      0 |
|        1 | any_occurrence | company_only | True                |            98 |      3 |
|        1 | any_occurrence | multipartite | False               |             5 |      0 |
|        1 | any_occurrence | multipartite | True                |            95 |      3 |
|        1 | first_time     | company_only | False               |           100 |      0 |
|        1 | first_time     | multipartite | False               |           100 |      0 |
|        3 | any_occurrence | company_only | True                |           100 |      4 |
|        3 | any_occurrence | multipartite | False               |             6 |      0 |
|        3 | any_occurrence | multipartite | True                |            94 |      5 |
|        3 | first_time     | company_only | False               |           100 |      0 |
|        3 | first_time     | multipartite | False               |           100 |      0 |

Saved outputs: metrics, top100 predictions, graph counts, standardized coefficients, new/repeat breakdown, experiment manifest, typed incidence matrices, node dictionaries and GraphML exports. Existing cleaned cases and participant-incidence files were not edited.
