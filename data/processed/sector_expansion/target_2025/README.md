# Sector graph expansion

- Cases: 9,593
- Node types: {'sector': 886, 'case': 9593, 'company': 14137, 'regulation': 2}
- Relationships: {'CHILD_OF': 866, 'INVOLVES_COMPANY': 24427, 'HAS_SECTOR': 14688, 'UNDER_REGULATION': 9593, 'OBSERVED_IN_SECTOR': 83636}
- Historical company-sector profile rows: 83,636
- A profile for target year Y uses only case dates strictly before January 1 of Y.
- Frequency counts distinct cases, deduplicating shared sector ancestors within each case.
- Recency is days from the latest historical case to the cutoff.
- OBSERVED_IN_SECTOR is a derived participation profile, not a verified company industry.
- Prefix hierarchy preserves source codes and zeros. Mixed NACE revisions need a separate verified crosswalk.
- 2026 is partial. Profiles using 2026 history carry history_includes_partial_year=True.
- Full-period GraphML and CSVs are exploratory; use --target-year for a historical graph.
- Existing training notebooks do not automatically consume the new edges; training integration is a later experiment.
- Existing fitted weights, metrics and visualizations describe the previous dataset.

Outputs: data/processed/sector_expansion/target_2025
