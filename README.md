# Predicting New Company Co-participation in EU Merger Cases

CSCE 5265 Social Network Analysis and Mining project (Ahmad Abdelaal, Fatema Hesham).
Proposal: `docs/SNAM.pdf`, slides: `docs/merger_case_proposal_updated_v3.pptx`.

## Layout

```
main.py                       runs the whole pipeline (steps 1, 1b, 2, 3)
config/aliases.csv            hand-curated name aliases, applied while parsing titles
config/cleaning_aliases.csv   verified typo/variant merges for cleaning rule R4
data/raw/                     original exports, never modified (git-ignored)
data/processed/               pipeline outputs: parquet tables, GraphML (git-ignored)
src/names.py                  title -> company name parsing and normalisation
src/prepare_data.py           step 1: cases.parquet, case_company_edges.parquet
src/clean_data.py             step 1b: cleaning rules R1-R7 -> *_clean.parquet
src/build_network.py          step 2: company network, measures, communities, snapshots (cleaned data)
src/feasibility.py            step 3: per-year positives, coverage, reachability (cleaned data)
notebooks/cleaning_eda.ipynb  self-contained: the code of all scripts, run from data/raw, plus the EDA
notebooks/explore.ipynb       interactive exploration (run main.py first)
results/reports/              markdown reports written by each step
results/tables/               CSV tables (cleaning log, snapshots, feasibility, network comparison)
results/figures/              charts saved by cleaning_eda.ipynb
docs/                         proposal, slides, data documentation
archive/                      old bundles kept for reference (git-ignored)
```

## Data

- `data/raw/case-data-M.json`: EC Competition Case Search export, merger instrument
  (https://competition-cases.ec.europa.eu/search?caseInstrument=M). Sole experimental source.
- `data/raw/eu_merger_control_database_data.csv`: DIW EU Merger Control Database (1990-2014),
  used to check EC coverage, dates and outcomes, and to fill 53 missing notification dates.

## Run

```
uv sync            # or use any Python 3.12 env with pandas, pyarrow, tabulate, networkx
uv run main.py     # runs all steps
```

## Processing decisions

- Companies come from `caseTitle` (always present, one string). `caseCompanies` is empty for
  ~3,986 cases and for ~1,276 holds alternative spellings/typos of the title.
- Parentheticals are removed from the whole title first (`(II)`, `(SEE IV/ECSC.1336)`), so a
  `/` inside brackets does not create a fake company like `35271)`.
- Title is split on `/`; names are uppercased, accent-stripped, typographic quotes/dashes
  mapped to ASCII (`SOTHEBY’S` = `SOTHEBY'S`), legal forms (`AG`, `LTD`, ...), `GROUP`/`HOLDING(S)`, `ET AL`
  and fund vintages (`EQT IV` -> `EQT`) stripped; placeholders (`JV`, `NEWCO`, `TARGET`) dropped.
- Names that differ only in spaces or hyphens are merged to their most frequent spelling
  (`DU PONT` -> `DUPONT`, `ABN-AMRO` -> `ABN AMRO`); 85 such names. This runs after
  `config/aliases.csv`, which covers other spellings of the same firm.
- Parents and subsidiaries are kept separate (`SIEMENS` vs `SIEMENS BUSINESS SERVICES`).
- Case date: EC notification date, else EC initiation date, else DIW notification date
  (fills 53 cases), else EC last decision date. `date_source` in `cases.parquet` records which.
- Network: two companies are linked when they appear in the same case. `company_edges.parquet`
  holds each pair with `weight` (shared cases), `first_year` and `case_ids`; `company_nodes.parquet`
  holds degree, weighted degree, approximate betweenness (1,000 sampled sources), component and
  Louvain community (seed 42, largest component only). `company_network.graphml` opens in Gephi.
- Only `M.` case IDs are kept (the export contains two `C.` cases).
- Outcomes: `outcome` in `cases.parquet` comes from the EC decision types (all years), taking
  the most final decision (prohibition > Phase 2 remedies > Phase 2 clearance > Phase 1
  remedies > Phase 1 clearance > referral > withdrawal). Also `phase2`, `remedies`, and
  `outcome_date` (adoption date). Agrees with DIW outcomes for 1990-2014 in about 98% of cases.
  When outcomes are used as features, only use cases whose `outcome_date` is before the cutoff.
