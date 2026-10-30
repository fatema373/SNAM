"""Step 1b: clean the case table and rebuild the network tables.

Runs after prepare_data.py. It does NOT need the raw EC JSON: it starts from the
company lists already parsed into data/processed/cases.parquet and fixes the problems
found in the data audit (see results/reports/cleaning_report.md).

Cleaning rules (Lecture 4, "graph identification": make sure the graph is right
before analysing it):

  R1  Drop ancillary procedures (case IDs ending in ".AP", e.g. "ILLUMINA / GRAIL
      (Interim measures ...)"). They are fines/interim-measure files about a merger
      that already has its own case, not new notifications. Keeping them repeats old
      links in later years and adds garbage names such as "GRAIL A)".
  R2  Drop cases without an initiation date (they cannot be placed in a yearly snapshot).
  R3  Repair title parsing artefacts left by brackets, e.g. "35271)" from
      "(IV/35271)" or "BNL)" from "ALBACOM (BT / BNL)".
  R4  Entity resolution, manual: merge verified spelling variants and typos
      (config/cleaning_aliases.csv).
  R5  Entity resolution, rule-based: merge names that are identical once spaces,
      hyphens, dots and apostrophes are ignored and "+" is read as "&"
      ("ABN-AMRO" = "ABN AMRO", "THYSSEN KRUPP" = "THYSSENKRUPP").
  R6  Flag (not drop) carve-out targets such as "CERTAIN ASSETS OF PFIZER" or
      "ABB HIGH VOLTAGE CABLE BUSINESS" as node_type = "asset". They are real
      participants; repeated asset labels require identity review.
  R7  Make generic placeholders case-specific: "HOTEL PORTFOLIO", "REAL ESTATE",
      "BIDCO" ... name a different object in every case, so one shared node would
      create false links between unrelated deals.
  R8  Exclude whole CVC/KKR identities listed in config/excluded_participants.csv.
      Keep the case and all remaining participants. Compound labels are never
      rewritten by deleting tokens; unresolved related names are exported for review.

Reads  data/processed/cases.parquet, config/cleaning_aliases.csv
Writes data/processed/cases_clean.parquet
       data/processed/case_company_edges_clean.parquet
       data/processed/company_edges_clean.parquet   (pairs, with Newman weights)
       data/processed/company_nodes_clean.parquet
       results/tables/cleaning_log.csv                      (every name change)
       results/reports/cleaning_report.md
"""

import json
import re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "results" / "reports"
TABLES = ROOT / "results" / "tables"
ALIASES = ROOT / "config" / "cleaning_aliases.csv"

# R3: names that are only a file reference left over from a bracket, e.g. "35271)",
# "ECSC1244)", "M695)", "E-1)". Anything else just loses the stray ")".
REFERENCE = re.compile(r"^(?:IV|ECSC|M|E-?)?[\d\-]*\d$")
# R3: one title whose bracket hid a company: "ALBACOM (BT / BNL)".
MANUAL_COMPANY_FIX = {"M.604": ["ALBACOM", "BT", "BNL"]}

# R6: words that mark a carve-out (part of a company) rather than a company.
ASSET_WORDS = re.compile(
    r"\b(?:ASSETS?|BUSINESS(?:ES)?|DIVISIONS?|PORTFOLIO|SUBSIDIARIES|CERTAIN|"
    r"ACTIVITIES|FRANCHISE|OPERATIONS|PART OF)\b")
# ...except real firms whose names contain those words.
ASSET_EXCEPTIONS = re.compile(
    r"ASSET MANAGEMENT|REAL ASSETS|^CK ASSET|BUSINESS (?:MEDIA|SERVICES|SYSTEMS|SOLUTIONS|MACHINES)")

# R7: a name made only of these words names no particular company ("HOTEL PORTFOLIO",
# "REAL ESTATE", "BIDCO"). Shared across cases it would wrongly join unrelated deals
# (Lecture 4: one reference standing for several entities), so each case gets its own node.
GENERIC_WORDS = {
    "PORTFOLIO", "PORTFOLIOS", "HOTEL", "HOTELS", "REAL", "ESTATE", "ASSET", "ASSETS",
    "PROPERTY", "PROPERTIES", "TARGET", "COMPANIES", "BIDCO", "TOPCO", "HOLDCO", "MIDCO",
    "SPV", "JVCO", "IN", "OF", "THE", "AND", "&",
}
KEEP_AS_FIRM = {"REAL"}  # "REAL" hypermarkets (Metro group) is a real firm

# User-selected exclusion policy; False is available for a sensitivity comparison.
REMOVE_CVC_KKR = True
EXCLUSIONS = ROOT / 'config' / 'excluded_participants.csv'


def excluded_participants() -> set[str]:
    """Reviewed whole canonical identities; no token deletion or substring matching."""
    return set(pd.read_csv(EXCLUSIONS)['canonical'])


def squash(name: str) -> str:
    """R5 key: ignore spaces, hyphens, dots and apostrophes; read '+' as '&'."""
    return re.sub(r"[\s\-\.’'°]", "", name.replace("+", "&"))


def fix_artefact(name: str) -> str | None:
    """R3: repair or drop a name that ends in an unmatched ')'."""
    if ")" not in name or "(" in name:
        return name
    cleaned = name.replace(")", "").strip()
    return None if not cleaned or REFERENCE.match(cleaned) else cleaned


def build_name_map(names: Counter, aliases: dict[str, str]) -> dict[str, str]:
    """Map every raw name to its canonical name (R4 first, then R5)."""
    after_alias = {n: aliases.get(n, n) for n in names}
    counts = Counter()
    for raw, n in names.items():
        counts[after_alias[raw]] += n

    groups = defaultdict(list)
    for name in counts:
        groups[squash(name)].append(name)
    # canonical spelling = the most frequent one (ties: alphabetical, for stability)
    canonical = {}
    for members in groups.values():
        best = sorted(members, key=lambda m: (-counts[m], m))[0]
        canonical.update({m: best for m in members})
    return {raw: canonical[after_alias[raw]] for raw in names}


def clean_cases(cases: pd.DataFrame, aliases: dict[str, str], remove_cvc_kkr: bool = REMOVE_CVC_KKR):
    log = []
    n0 = len(cases)

    ap = cases["case_id"].str.endswith(".AP")                              # R1
    nodate = cases["date"].isna() & ~ap                                     # R2
    cases = cases[~ap & ~nodate].copy()
    dropped = {"ancillary_procedures_AP": int(ap.sum()), "no_date": int(nodate.sum())}

    for case_id, fixed in MANUAL_COMPANY_FIX.items():                       # R3
        idx = cases.index[cases["case_id"] == case_id]
        for i in idx:
            if 'participant_source' in cases and cases.at[i, 'participant_source'] != 'title_fallback':
                continue
            log.append((case_id, str(list(cases.at[i, "companies"])), str(fixed), "R3 manual"))
            cases.at[i, "companies"] = fixed

    def repair(row):
        out = []
        for name in row["companies"]:
            new = fix_artefact(name)
            if new != name:
                log.append((row["case_id"], name, new or "(dropped)", "R3 bracket artefact"))
            if new:
                out.append(new)
        return out
    cases["companies"] = cases.apply(repair, axis=1)

    counts = Counter(name for names in cases["companies"] for name in names)
    name_map = build_name_map(counts, aliases)                              # R4 + R5
    for raw, new in name_map.items():
        if raw != new:
            rule = "R4 manual alias" if raw in aliases else "R5 spelling variant"
            log.append(("(all cases)", raw, new, rule))

    def canonical(names):
        out = []
        for name in names:
            new = name_map[name]
            if new not in out:            # a merge can create a duplicate inside a case
                out.append(new)
        return out
    cases["companies"] = cases["companies"].apply(canonical)

    if remove_cvc_kkr:                                                      # R8
        excluded = excluded_participants()
        def exclude(row):
            for name in row['companies']:
                if name in excluded:
                    log.append((row['case_id'], name, '(removed)', 'R8 resolved CVC/KKR exclusion'))
            return [name for name in row['companies'] if name not in excluded]
        cases['companies'] = cases.apply(exclude, axis=1)

    def split_generic(row):                                                  # R7
        out = []
        for name in row["companies"]:
            if name not in KEEP_AS_FIRM and set(name.split()) <= GENERIC_WORDS:
                new = f"{name} [{row['case_id']}]"
                log.append((row["case_id"], name, new, "R7 generic placeholder"))
                name = new
            out.append(name)
        return out
    cases["companies"] = cases.apply(split_generic, axis=1)
    cases["n_companies"] = cases["companies"].str.len()

    summary = {"cases_in": n0, **dropped, "cases_out": len(cases),
               "names_in": len(counts), "names_out": len(set(name_map.values()))}
    log = pd.DataFrame(log, columns=["case_id", "before", "after", "rule"])
    return cases.reset_index(drop=True), log, summary


def build_tables(cases: pd.DataFrame):
    edges = (cases[["case_id", "date", "year", "companies", "n_companies"]]
             .explode("companies").rename(columns={"companies": "company"})
             .dropna(subset=["company"]).reset_index(drop=True))

    rows = []
    for case in cases.itertuples():
        n = len(case.companies)
        for u, v in combinations(sorted(case.companies), 2):
            rows.append((u, v, case.date, case.year, case.case_id, 1.0 / (n - 1)))
    pairs = pd.DataFrame(rows, columns=["u", "v", "date", "year", "case_id", "newman"])
    pairs = (pairs.sort_values("date", kind="stable")
             .groupby(["u", "v"], as_index=False)
             .agg(weight=("case_id", "size"),          # number of shared cases
                  newman_weight=("newman", "sum"),     # sum of 1/(n-1) over shared cases
                  first_date=("date", "first"), first_year=("year", "first"),
                  case_ids=("case_id", list)))

    nodes = edges.groupby("company").agg(n_cases=("case_id", "size"),
                                         first_year=("year", "min"),
                                         last_year=("year", "max")).reset_index()
    partners = pd.concat([pairs[["u", "v"]].rename(columns={"u": "a", "v": "b"}),
                          pairs[["v", "u"]].rename(columns={"v": "a", "u": "b"})])
    nodes["degree"] = nodes["company"].map(partners.groupby("a").size()).fillna(0).astype(int)
    is_asset = (nodes["company"].str.contains(ASSET_WORDS)
                & ~nodes["company"].str.contains(ASSET_EXCEPTIONS)) \
        | nodes["company"].str.contains(r"\[M\.\d+\]$")   # R7 placeholders
    nodes["node_type"] = is_asset.map({True: "asset", False: "firm"})
    return edges, pairs, nodes


def report(summary, log, cases, edges, pairs, nodes, before) -> str:
    by_rule = log["rule"].value_counts()
    before_pairs = pd.Series(Counter(p for names in before.groupby("case_id")["company"].apply(list)
                                     for p in combinations(sorted(names), 2)))   # pair -> shared cases
    biggest = (log[log["rule"].str.startswith(("R4", "R5"))]
               .assign(cases=lambda d: d["before"].map(before["company"].value_counts()))
               .sort_values("cases", ascending=False).head(15))
    lines = [
        "# Cleaning report",
        "",
        "## Records",
        f"- Cases in: {summary['cases_in']:,}",
        f"- R1 dropped ancillary procedures (.AP): {summary['ancillary_procedures_AP']}",
        f"- R2 dropped cases without a date: {summary['no_date']}",
        f"- Cases out: {summary['cases_out']:,}",
        f"- Cases with 0 / 1 / 2+ participants after cleaning: "
        f"{(cases['n_companies'] == 0).sum()} / {(cases['n_companies'] == 1).sum()} / "
        f"{(cases['n_companies'] >= 2).sum()}",
        "- CVC/KKR exclusion uses whole canonical names in config/excluded_participants.csv.",
        "- Cases and unrelated compound participant labels are retained; no substring deletion.",
        "",
        "## Names (entity resolution)",
        f"- Distinct names before: {summary['names_in']:,}; after merging (R4-R5): "
        f"{summary['names_out']:,}; after splitting placeholders (R7): {len(nodes):,}",
        *[f"- {rule}: {n} changes" for rule, n in by_rule.items()],
        f"- R6 carve-out nodes flagged as 'asset': {(nodes['node_type'] == 'asset').sum():,}",
        "",
        "## Network tables, before -> after",
        "| table | before | after |",
        "|---|---:|---:|",
        f"| case-company edges | {len(before):,} | {len(edges):,} |",
        f"| companies | {before['company'].nunique():,} | {len(nodes):,} |",
        f"| company pairs | {len(before_pairs):,} | {len(pairs):,} |",
        f"| pairs seen in 2+ cases | {(before_pairs > 1).sum():,} | {(pairs['weight'] > 1).sum():,} |",
        "",
        "## Merges that touch the most cases",
        biggest[["before", "after", "rule", "cases"]].to_markdown(index=False),
        "",
    ]
    return "\n".join(lines)


def main():
    cases = pd.read_parquet(PROCESSED / "cases.parquet")
    before = pd.read_parquet(PROCESSED / "case_company_edges.parquet")
    aliases = pd.read_csv(ALIASES).set_index("variant")["canonical"].to_dict()

    cases, log, summary = clean_cases(cases, aliases)
    edges, pairs, nodes = build_tables(cases)

    REPORTS.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    cases.to_parquet(PROCESSED / "cases_clean.parquet", index=False)
    # Keep CSVs convenient to inspect while parquet retains list-valued columns.
    csv_cases = cases.copy()
    for column in ['companies', 'companies_raw', 'sectors', 'sector_labels_raw', 'decision_types']:
        if column in csv_cases:
            csv_cases[column] = csv_cases[column].map(lambda values: json.dumps(list(values), ensure_ascii=False))
    csv_cases.to_csv(PROCESSED / 'cases_clean.csv', index=False)
    edges.to_parquet(PROCESSED / "case_company_edges_clean.parquet", index=False)
    pairs.to_parquet(PROCESSED / "company_edges_clean.parquet", index=False)
    nodes.to_parquet(PROCESSED / "company_nodes_clean.parquet", index=False)
    log.to_csv(TABLES / "cleaning_log.csv", index=False)
    remaining = nodes[nodes['company'].str.contains(r'CVC|KKR|KOHLBERG', regex=True)]
    remaining.to_csv(TABLES / 'remaining_cvc_kkr_labels_for_review.csv', index=False)
    text_counts = cases['n_companies'].value_counts()
    pd.DataFrame([{'participants_after_cleaning': n, 'cases': int(text_counts.get(n, 0))}
                  for n in [0, 1]]).to_csv(TABLES / 'cases_with_fewer_than_two_participants.csv', index=False)
    text = report(summary, log, cases, edges, pairs, nodes, before)
    (REPORTS / "cleaning_report.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
