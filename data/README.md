# Merger source and processed data

This repository includes the European Commission merger-case source export used by the canonical pipeline and its regenerated outputs. The source portal is https://competition-cases.ec.europa.eu/search. The export spans 1990 through partial 2026; it is a frozen research snapshot, not a complete live registry.

- `raw/case-data-M.json`: unchanged source JSON; the pipeline accepts only `M.` cases.
- `processed/cases.parquet`: extracted records before case/name cleaning.
- `processed/cases_clean.parquet` and `processed/cases_clean.csv`: canonical cleaned records and original participant-source provenance.
- `processed/case_company_edges*.parquet`: case-participant incidence before/after cleaning.
- `processed/company_edges*.parquet`, `company_nodes*.parquet`, and `company_network.graphml`: company projection tables and exploratory network.
- `processed/sector_expansion/`: full typed graph, node/edge CSVs, source-sector hierarchy, annual historical company-sector profiles, and input/code fingerprints.
- `processed/sector_expansion/target_2025/`: equivalent export restricted to cases before 1 January 2025.

Run `.venv/bin/python main.py` from the repository root after installing project dependencies to regenerate canonical outputs. Detailed rules and output schemas are in [the preprocessing guide](../docs/PREPROCESSING_AND_GRAPH.md).

The full-period graph is exploratory. For prediction, use the target-specific graph or select the matching `target_year` in historical profiles. Sector relationships represent participation in sector-tagged cases, not verified company industries. Source NACE revisions have not been harmonized. Historical public availability of revised metadata and full-export identity mappings remains unverified.

Model caches and archived copies are excluded from Git. The revised-data retraining is in [the sector temporal notebook](../notebooks/sector_temporal_retraining.ipynb), with outputs in `results/analysis/sector_temporal_retraining/`. Other saved model directories retain their earlier dataset results.
