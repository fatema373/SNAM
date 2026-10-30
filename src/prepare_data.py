"""Step 1: build the case table and the case-company edge list from the EC export.

Reads  data/raw/case-data-M.json
Writes data/processed/cases.parquet
       data/processed/case_company_edges.parquet
       results/reports/data_prep_report.md
"""

import json
from pathlib import Path

import pandas as pd

from names import load_aliases, parse_participants, spelling_variants

ROOT = Path(__file__).resolve().parent.parent
RAW_JSON = ROOT / "data" / "raw" / "case-data-M.json"
ALIASES = ROOT / "config" / "aliases.csv"
PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "results" / "reports"

# The event date of a case is its initiation date (when the Commission opened the case file).
# It has the fewest missing values; cases without one are dropped in cleaning (R2).
DATE_COLUMN = "initiation_date"

# Case outcome from the set of EC decision types, checked in order: the first rule whose
# labels appear in the case wins, so a final Phase 2 decision beats the Phase 1 steps.
# Art. 4(5) and Art. 22 referrals bring cases TO the Commission and are not outcomes.
WITHDRAWN = {"Withdrawn", "Aborted / withdrawn", "Aborted / withdrawn (N/2)"}
OUTCOME_RULES = [
    ("prohibited", {"Art. 8(3)"}),
    ("phase2_remedies", {"Art. 8(2) with conditions & obligations"}),
    ("phase2_cleared", {"Art. 8(1)", "Art. 8(2)"}),
    ("phase1_remedies", {"Art. 6(1)(b) with conditions & obligations"}),
    ("phase1_cleared", {"Art. 6(1)(b)"}),
    ("referred_to_member_state", {"Art. 4(4) - Full referral", "Art. 9(3) full referral"}),
    ("withdrawn", WITHDRAWN),          # Phase 1 or Phase 2 (see the phase2 flag)
    ("outside_scope", {"Art. 6(1)(a)"}),
    ("phase2_pending", {"Art. 6(1)(c)"}),
]

def first(meta: dict, key: str) -> str | None:
    values = meta.get(key) or []
    return values[0] if values else None


def parse_sectors(meta: dict) -> list[str]:
    """'{"code":"NaceSectorsG_46","label":"G.46 - ..."}' -> 'G.46'"""
    codes = []
    for raw in meta.get("caseSectors") or []:
        label = json.loads(raw).get("label", "")
        codes.append(label.split(" - ")[0].strip())
    return codes


def parse_decisions(record: dict) -> dict[str, pd.Timestamp | None]:
    """Decision type label -> earliest adoption date of a decision with that type."""
    types = {}
    for decision in record.get("decisions", []):
        meta = decision["metadata"]
        adopted = pd.to_datetime(first(meta, "decisionAdoptionDate"), errors="coerce")
        for raw in meta.get("decisionTypes") or []:
            label = json.loads(raw)["label"]
            if label not in types or (pd.notna(adopted) and
                                      (pd.isna(types[label]) or adopted < types[label])):
                types[label] = adopted
    return types


def classify_outcome(types: dict) -> tuple[str, pd.Timestamp | None]:
    """Return (outcome, adoption date of the decision that set it)."""
    for outcome, labels in OUTCOME_RULES:
        hits = [types[label] for label in labels if label in types]
        if hits:
            dates = [d for d in hits if pd.notna(d)]
            return outcome, (min(dates) if dates else None)
    return ("no_decision" if not types else "other"), None


def load_cases(aliases: dict[str, str]) -> tuple[pd.DataFrame, dict[str, str]]:
    with RAW_JSON.open(encoding="utf-8") as f:
        raw = json.load(f)

    rows = []
    for case_id, record in raw.items():
        if not case_id.startswith("M."):  # export contains a couple of non-merger cases
            continue
        meta = record["metadata"]
        title = first(meta, "caseTitle") or ""
        companies, participant_source, companies_raw = parse_participants(meta, title, aliases)
        types = parse_decisions(record)
        outcome, outcome_date = classify_outcome(types)
        rows.append({
            "case_id": case_id,
            "case_num": int(case_id.split(".")[1]),
            "title": title,
            "companies": companies,
            "companies_raw": companies_raw,
            "participant_source": participant_source,
            "notification_date": first(meta, "caseNotificationDate"),
            "initiation_date": first(meta, "caseInitiationDate"),
            "last_decision_date": first(meta, "caseLastDecisionDate"),
            "simplified": first(meta, "caseSimplifiedProcedure"),
            "regulation": first(meta, "caseRegulation"),
            "sectors": parse_sectors(meta),
            "sector_labels_raw": [json.loads(s).get('label', '') for s in meta.get('caseSectors') or []],
            "decision_types": sorted(types),
            "outcome": outcome,
            "outcome_date": outcome_date,  # when the outcome became known (leakage guard)
            "phase2": "Art. 6(1)(c)" in types,
            "remedies": outcome in ("phase1_remedies", "phase2_remedies"),
        })

    cases = pd.DataFrame(rows)
    variants = spelling_variants(cases["companies"])
    cases["companies"] = cases["companies"].map(
        lambda names: list(dict.fromkeys(variants.get(n, n) for n in names)))
    for col in ["notification_date", "initiation_date", "last_decision_date", "outcome_date"]:
        cases[col] = pd.to_datetime(cases[col], errors="coerce")
    cases["date"] = cases[DATE_COLUMN]
    cases["year"] = cases["date"].dt.year.astype("Int64")
    cases["n_companies"] = cases["companies"].str.len()
    return cases.sort_values(["date", "case_num"]).reset_index(drop=True), variants


def build_edges(cases: pd.DataFrame) -> pd.DataFrame:
    dated = cases.dropna(subset=["date"])
    edges = dated[["case_id", "date", "year", "companies"]].explode("companies")
    edges = edges.rename(columns={"companies": "company"}).dropna(subset=["company"])
    return edges.reset_index(drop=True)  # parse_title already de-duplicates within a case


def write_report(cases: pd.DataFrame, edges: pd.DataFrame, variants: dict[str, str]) -> str:
    n_pairs = sum(n * (n - 1) // 2 for n in cases["n_companies"])
    per_year = cases.groupby("year").agg(cases=("case_id", "size"),
                                         mean_companies=("n_companies", "mean"))
    per_year.index = per_year.index.astype(str)
    top = edges["company"].value_counts().head(20)
    period = pd.cut(cases["year"].astype(float), [1989, 1999, 2009, 2019, 2026],
                    labels=["1990-99", "2000-09", "2010-19", "2020-26"])
    outcomes = pd.crosstab(cases["outcome"], period, margins=True, margins_name="total")
    sample = ", ".join(f"{a} -> {b}" for a, b in sorted(variants.items())[:3])
    lines = [
        "# Data preparation report",
        "",
        "## Cases and graph",
        f"- Merger (M.) cases in export: {len(cases):,}",
        f"- Participant sources: {cases['participant_source'].value_counts().to_dict()}",
        "- Prefer caseCompanies; use slash-separated titles only when company metadata is empty.",
        "- Original structured names and source sector labels are retained for audit.",
        f"- Date: {DATE_COLUMN}; cases without one (dropped from edges): {cases['date'].isna().sum():,}",
        f"- Cases with 0 / 1 / 2+ parsed companies: "
        f"{(cases['n_companies'] == 0).sum():,} / {(cases['n_companies'] == 1).sum():,} / "
        f"{(cases['n_companies'] >= 2).sum():,}",
        f"- Spacing/hyphen spelling variants merged: {len(variants):,} names into "
        f"{len(set(variants.values())):,} (e.g. {sample})",
        f"- Case-company edges: {len(edges):,}",
        f"- Distinct companies: {edges['company'].nunique():,}",
        f"- Within-case company pairs (with repeats): {n_pairs:,}",
        "",
        "## Case outcomes (from EC decision types)",
        f"- Cases with a Phase 2 investigation: {cases['phase2'].sum():,}",
        f"- Cases with remedies: {cases['remedies'].sum():,}",
        "",
        outcomes.to_markdown(),
        "",
        "## Cases per year",
        per_year.to_markdown(floatfmt=".2f"),
        "",
        "## Most frequent companies (check these for aliases)",
        top.to_frame("cases").to_markdown(),
        "",
    ]
    return "\n".join(lines)


def main():
    PROCESSED.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    aliases = load_aliases(ALIASES)
    cases, variants = load_cases(aliases)
    edges = build_edges(cases)

    cases.to_parquet(PROCESSED / "cases.parquet", index=False)
    edges.to_parquet(PROCESSED / "case_company_edges.parquet", index=False)
    report = write_report(cases, edges, variants)
    (REPORTS / "data_prep_report.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
