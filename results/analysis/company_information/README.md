# Repeat pairs with outside information

[Notebook](../../../notebooks/company_information.ipynb)

Run on 31 October 2026 on the current dataset. The data hash is in the manifest.

## Result

**Company types and EC documents did not improve the model.** Validation chose both together, and that option found 18 of 300 on 2023–2025, against 21 for the baseline. The difference is −3.0, with a 95% case-level interval from −10.5 to +4.0.

| 2023–2025, repeat pairs, top 100 per year | Correct /300 | Precision | Recall | F1 | Accuracy |
|---|---:|---:|---:|---:|---:|
| Baseline: logistic ranking | 21 | 7.0% | 19.8% | 10.3% | 99.41% |
| **Frozen choice:** company types + documents | 18 | 6.0% | 17.0% | 8.9% | 99.40% |
| Documents only | 22 | 7.3% | 20.8% | 10.8% | 99.41% |
| Company types only | 19 | 6.3% | 17.9% | 9.4% | 99.40% |
| Predicting no link at all | 0 | 0% | 0% | 0% | 99.83% |

Documents alone found one more pair than the baseline, but validation did not choose that option, so it is not promoted. At the top 1,000 per year, every option finds 55 of 106, because reranking keeps the same list.

**Accuracy cannot show progress here.** With 61,820 candidates and 106 real pairs, predicting no link is more accurate than any model, because each wrong guess lowers accuracy.

## What the new information shows

In logistic's top 1,000 lists for target years 2015–2025, across 11,000 pair-years:

| Pair | Pair-years | Real pairs | Rate |
|---|---:|---:|---:|
| Neither company labelled investor | 5,869 | 70 | 1.2% |
| One investor | 3,649 | 93 | 2.5% |
| Both investors | 1,482 | 76 | 5.1% |
| One investor and one corporate | 416 | 29 | 7.0% |

Among last-shared-case flags, the rate ranges from 1.1% for sole control to 3.0% for real estate. These rates are descriptive and include the test years. A real relationship exists, but it did not improve the ranking beyond what history already captures.

## Tuning

[The tuning notebook](../../../notebooks/company_information_tuning.ipynb) tried 43 options: logistic regression with 4 settings, boosted trees with 2, random forest, and the keyword flags, company types and documents' wording (TF-IDF reduced to 20 dimensions, with company-name words removed), alone and combined.

**Tuning did not help either.** Validation chose random forest with keyword flags, at 27 of 300 on 2020–2022, and it fell to 19 of 300 on 2023–2025, against 21 for the baseline. The difference is −2.0, with a 95% interval from −10.0 to +6.0. Precision was 6.3%, recall 17.9% and accuracy 99.40%.

The highest test score of any option was 22 of 300 (7.3% precision, 20.8% recall). None was chosen by validation, so none is promoted. Results are in [`tuning/`](tuning/test_summary.csv). The document text is cached in `data/external`, which Git ignores.

## Method

- **Company types:** 202 names labelled investor, financial or corporate by hand, in [`company_types.csv`](company_types.csv). 28.5% of pairs have both companies labelled.
- **Documents:** 2,915 public EC documents, one for the pair's last shared case, of which 2,686 were usable English text. Each is reduced to [eight flags](case_document_flags.csv), with no company names. The PDFs are not stored in the project.
- **No future information:** a document counts only if published before the target year, which covers 82.1% of pairs. Target-year documents are never used.
- **Reranking:** logistic regression on the baseline score plus new features, on logistic's top 1,000 repeat pairs per year. Fit from target year 2015, choose on 2020–2022, and each test year refits on all earlier years.

## Limits

Reranking cannot recover real pairs outside the list: it holds 55 of the 106 test-year repeats. Keyword flags are a simple use of the documents, so this does not rule out richer text methods. Company labels were made by hand from current knowledge, have not been reviewed, and may use some later knowledge. Training has only 239 positives across all years. The evaluation years were used in earlier experiments, the results use one seed, and pairs from one case are dependent.

## Files

- [Test metrics](test_metrics.csv)
- [Test summary](test_summary.csv)
- [Test by year](test_by_year.csv)
- [Validation selection](validation_selection.csv)
- [Candidate pool](candidate_pool.csv)
- [Companies to look up in Orbis or SDC](companies_to_lookup.csv)
- [Frozen selection](selection_frozen.json)
- [Settings and input hash](manifest.json)
