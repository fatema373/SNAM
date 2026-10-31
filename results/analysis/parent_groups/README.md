# Repeat pairs with companies grouped by parent

[Notebook](../../../notebooks/parent_groups.ipynb)

Run on 31 October 2026 on the current dataset. This is a separate test: `data/processed` was not changed. The data hash is in the manifest.

## Result

**Grouping did not help.** Logistic regression on repeat pairs found 19 of 300 with grouped names, against 21 of 300 with the original names. On the same target, the difference is −2.0, with a 95% case-level interval from −6.0 to +2.0, so it is within noise.

| 2023–2025, repeat pairs | Correct /300 | Precision | Recall | Top 1000 recall | AP | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Original names, own target (106 real pairs) | 21 | 7.0% | 19.8% | 51.9% | 0.066 | 0.908 |
| Grouped names, own target (114 real pairs) | 19 | 6.3% | 16.7% | 50.0% | 0.061 | 0.909 |

Grouping changes which pairs count as real, so both models are also scored on the same grouped target of 114 real pairs:

| Same target, 2023–2025 | Top 10 | Top 50 | Top 100 | Top 500 | Top 1000 |
|---|---:|---:|---:|---:|---:|
| Original names | 6 | 15 | 21 | 45 | 57 |
| Grouped names | 5 | 11 | 19 | 48 | 57 |

On 2020–2022, both found 24 of 300 on the same target.

**Why it did not help:** the hoped-for gain was more history for pairs that had met only once, and that did not happen. On 2023–2025, 90 of 114 repeats (79%) had met once with grouped names, against 83 of 106 (78%) with the original names.

## The groups

[`parent_mapping.csv`](parent_mapping.csv) maps 253 labels to 64 parents, from the 100 most active labels. It changes 549 of 25,000+ rows, and 54 rows merge inside a case. Companies through 2025 go from 14,640 to 14,387.

Left out, to avoid using future knowledge or merging different firms:

- Businesses later sold or spun off, such as Volvo Cars and Daimler Truck.
- Joint ventures that carry another firm's name, such as Fujitsu Siemens and Sony Ericsson.
- Sold units labelled as assets or businesses.
- Separate firms sharing a name, such as the Mitsubishi and Mitsui group companies.
- Later owners with a different name, such as Fortis into BNP Paribas.

`PSP` is merged into `PSPIB`, `WARBURG` into `WARBURG PINCUS` and `PLATINUM` into `PLATINUM EQUITY`, based on their case titles and partners.

## Method

Same model, years and rules as [repeat pairs](../repeat_pairs/README.md): 11 historical features, fit through 2019 for validation, and each test year refits on all earlier years. For the same-target table, the original model's ranked list is converted to groups, self-pairs and duplicates are removed, and the list is scored against grouped real pairs. The original model reproduces 21 of 300, and the notebook checks this.

## Limits

The groups rest on names in the data and hand review, not on ownership records, and nobody else has reviewed them yet. Only name variants of the top 100 labels are grouped, and ownership that does not show in the name is missed, so this does not rule out a full corporate-ownership dataset. `AXA PRIVATE EQUITY` stays under AXA although it later became Ardian. The evaluation years were used in earlier experiments, the results use one seed, and pairs from one case are dependent.

## Files

- [Parent mapping](parent_mapping.csv)
- [Own target summary](own_target_summary.csv)
- [Same target summary](same_target_summary.csv)
- [Own target by year](own_target_by_year.csv)
- [Same target by year](same_target_by_year.csv)
- [Repeat history](repeat_history.csv)
- [Settings and input hash](manifest.json)
