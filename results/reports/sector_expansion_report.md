# Sector graph expansion

- Cases: 10,169
- Node types: {'sector': 1058, 'case': 10169, 'company': 14878, 'regulation': 2}
- Relationships: {'CHILD_OF': 1038, 'INVOLVES_COMPANY': 25944, 'HAS_SECTOR': 15998, 'UNDER_REGULATION': 10169, 'OBSERVED_IN_SECTOR': 91462}
- Historical company-sector profile rows: 1,252,119
- A profile for target year Y uses only case dates strictly before January 1 of Y.
- Frequency counts distinct cases, deduplicating shared sector ancestors within each case.
- Recency is days from the latest historical case to the cutoff.
- OBSERVED_IN_SECTOR is a derived participation profile, not a verified company industry.
- Prefix hierarchy preserves source codes and zeros. Mixed NACE revisions need a separate verified crosswalk.
- 2026 is partial. Profiles using 2026 history carry history_includes_partial_year=True.
- Full-period GraphML and CSVs are exploratory; use --target-year for a historical graph.
- Existing training notebooks do not automatically consume the new edges; training integration is a later experiment.
- Existing fitted weights, metrics and visualizations describe the previous dataset.

Outputs: data/processed/sector_expansion
