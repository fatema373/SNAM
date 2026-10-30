# Merger preprocessing and sector graph

Updated 30 October 2026. This is the canonical pipeline; older teaching notebooks contain earlier extraction rules.

## Run

From the SNAM folder:

```sh
.venv/bin/python main.py
```

This prepares and cleans data, builds the sector-enriched graph, and refreshes network, feasibility and exclusion-comparison reports. It does not train prediction models.

For only the data and graph preparation:

```sh
.venv/bin/python src/prepare_data.py
.venv/bin/python src/clean_data.py
.venv/bin/python src/build_sector_graph.py
```

To export a historical graph for predicting 2025:

```sh
.venv/bin/python src/build_sector_graph.py --target-year 2025
```

This creates `data/processed/sector_expansion/target_2025/`, using only initiation dates before 1 January 2025. The command does not overwrite the full-period export.

## Preprocessing rules

1. Read unchanged `data/raw/case-data-M.json` and accept only IDs starting `M.`.
2. Prefer nonempty `caseCompanies` entries. Some entries contain several slash-separated names; split those with legal-form slash protection. Keep original entries in `companies_raw` and record `participant_source`.
3. If metadata is empty, parse the title only when it contains a participant separator `/`. Slashes inside `A/S`, `NV/SA`, `SA/NV` and parenthetical references are protected. Otherwise leave the participant list empty.
4. Trim whitespace, standardize capitalization/accents/typography, apply existing suffix and placeholder rules, aliases and spelling consolidation, and deduplicate within cases. The latest external repo's whitespace formatting is included; its decision/attachment bug is not copied.
5. Drop `.AP` ancillary procedures and cases without initiation dates from the modeling dataset. Preserve the raw input.
6. Apply title-specific repairs only to title-derived participants. Never overwrite populated company metadata with a title repair.
7. Exclude complete canonical identities in `config/excluded_participants.csv`. Keep cases and remaining participants. Never delete CVC/KKR tokens inside other names. Related or compound names requiring additional review are listed in `results/tables/remaining_cvc_kkr_labels_for_review.csv`.
8. Preserve all source sector codes and descriptions. Do not impute missing legal articles. Keep generic participant objects case-specific and flag asset-like labels.

Suffix removal and aliases remain heuristic entity resolution. In particular, funds and subsidiaries may be consolidated by existing rules. The participant-source change does not make these identities independently verified.

## Graph extension

Node types: Case, Company, Sector, Regulation. There are no Document or Decision nodes.

| Relationship | Meaning |
|---|---|
| Case → INVOLVES_COMPANY → Company | Cleaned participation |
| Case → HAS_SECTOR → Sector | Sector reported for the case |
| Case → UNDER_REGULATION → Regulation | Source regulation identifier |
| Sector → CHILD_OF → Sector | Source-code prefix hierarchy |
| Company → OBSERVED_IN_SECTOR → Sector | Derived historical participation profile |

Sector levels are section, division, group and class. Example: `C.10.52 → C.10.5 → C.10 → C`. Codes stay strings, so `A.01.21` retains its leading zero.

The source appears to mix NACE revisions. The hierarchy is syntactic, based on the supplied code, not a verified revision crosswalk. Source descriptions are preserved rather than replaced with a hard-coded sector dictionary.

Company–sector membership means participation in sector-tagged cases, not independently verified company industry. Each case counts once per company/sector even when several detailed sectors share an ancestor. Profiles contain frequency (`n_cases`), first/last case dates, cutoff date and days since the latest case (`recency_days`).

For target year Y, use only rows with `target_year == Y` from the history table. Every contributing case date is strictly before January 1 of Y. 2026 is partial; profiles using that year are explicitly flagged. Event-date filtering does not establish historical public availability of retrospectively updated metadata. Canonical identity mappings are still fitted from the complete export.

## Scripts and data

| File | Purpose |
|---|---|
| `main.py` | Run the whole canonical pipeline |
| `src/prepare_data.py` | Merger extraction, participant sources, dates and sectors |
| `src/names.py` | Participant parsing and name normalization |
| `src/clean_data.py` | Exclusions, identity cleaning and base network tables |
| `src/build_sector_graph.py` | Extended graph, hierarchy and historical profiles |
| `data/raw/case-data-M.json` | Unchanged source export |
| `data/processed/cases_clean.parquet` | Cleaned cases with list-valued fields and provenance |
| `data/processed/cases_clean.csv` | Readable equivalent; list fields use JSON arrays |
| `data/processed/case_company_edges_clean.parquet` | Case–company incidence |
| `data/processed/sector_expansion/extended_network.graphml` | Complete exploratory typed graph |
| `data/processed/sector_expansion/graph_nodes.csv` | Typed node table |
| `data/processed/sector_expansion/graph_edges.csv` | Typed relationship table |
| `data/processed/sector_expansion/sector_nodes.csv` | Sector codes, levels and source descriptions |
| `data/processed/sector_expansion/sector_hierarchy_edges.csv` | Child/parent sector edges |
| `data/processed/sector_expansion/case_sector_edges.parquet` | Dated original case–sector incidence |
| `data/processed/sector_expansion/company_sector_events.parquet` | Dated company–sector memberships including ancestors |
| `data/processed/sector_expansion/company_sector_history.parquet` | Annual forecast-cutoff profiles |
| `data/processed/sector_expansion/company_sector_profiles_latest.csv` | Latest annual profiles; includes partial 2026 history |
| `data/processed/sector_expansion/manifest.json` | Input/code fingerprints, policies and graph counts |
| `results/reports/cleaning_report.md` | Cleaning and exclusion counts |
| `results/reports/sector_expansion_report.md` | Extended graph summary and limitations |
| `results/tables/cleaning_log.csv` | Rule-by-rule identity changes and exclusions |

Previous canonical data were retained at `data/processed/archive/before_structured_preprocessing_2026-10-30/` so earlier results can still be interpreted against their original dataset.

## Model compatibility

Existing fitted weights, model metrics and notebook visualizations predate this dataset change. They are not results for the new dataset and have not been retrained. The existing model notebooks do not automatically consume the additional hierarchy or company–sector edges. Use the new graph builder/history tables when implementing the next controlled modeling comparison.
