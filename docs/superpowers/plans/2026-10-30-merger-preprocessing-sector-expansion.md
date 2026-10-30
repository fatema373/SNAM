# Merger preprocessing and sector expansion implementation plan

> **For agentic workers:** Implement inline using superpowers:executing-plans and test-driven-development. The user explicitly requested implementation in the current project.

**Goal:** Prefer structured merger participants, retain name cleaning, exclude resolved CVC/KKR names, and export a sector-enriched graph with historical company-sector profiles.

**Architecture:** Keep `main.py` as the canonical entry point. Extend the existing extraction and cleaner, then add `src/build_sector_graph.py` for sector hierarchy, derived company-sector relationships and cutoff-specific exports. Existing model training is outside scope; its outputs must be identified as belonging to the previous dataset.

**Tech Stack:** Existing Python, pandas, NetworkX, parquet and CSV.

**Spec:** User instructions in this chat: M. cases only; use nonempty caseCompanies before slash-separated title fallback; retain formatting and cleaning; sector hierarchy and company-sector history, without documents. Earlier instruction excludes CVC/KKR participants, not their entire cases.

## Constraints and review focus

- Work in the attached checkout; preserve existing untracked tests. No commit, push or retraining is requested.
- Empty structured values may fall back only to titles containing a genuine participant slash; legal suffixes and reference slashes are protected.
- Populated structured names take precedence, including over old title-specific repairs.
- Exclude reviewed whole identities, never delete substrings from compound names; retain an audit of unresolved names containing those tokens.
- Preserve all sector codes, including zeros. Derive syntactic parents without asserting a verified NACE revision crosswalk.
- Profile and forecast graph for year Y must use cases dated strictly before January 1 of Y. Deduplicate ancestor membership per case.
- Export raw name provenance, full-period exploratory graph, historical profiles, and a source/policy manifest. Flag partial 2026 and stale model outputs.

## Tasks

1. Participant extraction and exclusion (`src/names.py`, `src/prepare_data.py`, `src/clean_data.py`, tests).
   - [x] Write and run failing tests for structured precedence, combined entries, no-slash fallback, legal forms, merger filtering, exclusions and manual-repair precedence.
   - [x] Implement `parse_participants(meta, title, aliases)` and preserve raw/source fields; update reports and clean exclusion policy.
   - [x] Run focused and full tests.
2. Sector expansion (`src/build_sector_graph.py`, tests).
   - [x] Write and run failing tests for hierarchical codes, ancestor deduplication, frequency/recency and future isolation.
   - [x] Implement hierarchy tables, dated incidence, historical profiles and typed graph, with full and target-year export CLI.
   - [x] Test graph round-trip and empty input behavior; run full tests.
3. Integration, regeneration and documentation (`main.py`, `src/robustness.py`, README, reports).
   - [x] Add graph build to pipeline; make robustness compare intact identities against reviewed exclusions.
   - [x] Regenerate canonical outputs and verify hashes, counts, identifiers, exclusions, hierarchy and historical cutoffs.
   - [x] Document scripts/data, policy and compatibility of old model outputs; obtain final code review.

## Verification record

- Baseline: 21 tests passed. Final: 33 tests passed.
- Participant-source and exclusion tests were observed failing before implementation, then passing.
- Sector tests cover parent codes, ancestor deduplication, recency, target isolation, GraphML round-trip and empty histories.
- Final independent review found one empty full-period export defect. A regression test reproduced it; the fix writes complete empty exports and passes the full suite. No other important findings were reported.
- Main pipeline and full/2025 graph export completed; actual data verified for M.-only IDs, uniqueness, exclusions, cutoff dates, graph counts and fingerprints.
- Existing checkout reused as requested by host instructions. No commit, push or model training performed.
