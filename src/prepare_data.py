"""Step 1: build the case table and the case-company edge list from the EC export.

Reads  data/raw/case-data-M.json (+ the DIW CSV for a coverage audit)
Writes data/processed/cases.parquet
       data/processed/case_company_edges.parquet
       results/reports/data_prep_report.md
"""

import json
from pathlib import Path

import pandas as pd

from names import load_aliases, parse_title, spelling_variants

ROOT = Path(__file__).resolve().parent.parent
RAW_JSON = ROOT / "data" / "raw" / "case-data-M.json"
RAW_DIW = ROOT / "data" / "raw" / "eu_merger_control_database_data.csv"
ALIASES = ROOT / "config" / "aliases.csv"
PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "results" / "reports"

# Fallback order for the event (start) date of a case. DIW only fills cases where
# the EC export has neither a notification nor an initiation date.
DATE_COLUMNS = ["notification_date", "initiation_date", "diw_notification_date",
                "last_decision_date"]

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

# Our outcome -> equivalent DIW outcome labels, for the agreement check.
DIW_OUTCOME_MATCH = {
    "prohibited": ["prohibition"],
    "phase2_remedies": ["ph2 rem"],
    "phase2_cleared": ["ph2 clear"],
    "phase1_remedies": ["ph1 rem"],
    "phase1_cleared": ["ph1 clear"],
    "referred_to_member_state": ["referral to MS"],
    "withdrawn": ["ph1 withdrawal", "ph2 withdrawal"],
    "other": ["other"],
}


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


def load_diw() -> pd.DataFrame:
    """One row per DIW case (1990-2014) with its notification date and outcome."""
    diw = pd.read_csv(RAW_DIW, sep=";", encoding="latin-1", low_memory=False,
                      usecols=["casen", "notdate", "notyear", "outcome"])
    diw = diw.drop_duplicates("casen")
    diw["notdate"] = pd.to_datetime(diw["notdate"], format="%d.%m.%Y", errors="coerce")
    return diw[diw["notyear"].between(1990, 2014)].reset_index(drop=True)


def load_cases(aliases: dict[str, str], diw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    with RAW_JSON.open(encoding="utf-8") as f:
        raw = json.load(f)

    rows = []
    for case_id, record in raw.items():
        if not case_id.startswith("M."):  # export contains a couple of non-merger cases
            continue
        meta = record["metadata"]
        title = first(meta, "caseTitle") or ""
        types = parse_decisions(record)
        outcome, outcome_date = classify_outcome(types)
        rows.append({
            "case_id": case_id,
            "case_num": int(case_id.split(".")[1]),
            "title": title,
            "companies": parse_title(title, aliases),
            "notification_date": first(meta, "caseNotificationDate"),
            "initiation_date": first(meta, "caseInitiationDate"),
            "last_decision_date": first(meta, "caseLastDecisionDate"),
            "simplified": first(meta, "caseSimplifiedProcedure"),
            "regulation": first(meta, "caseRegulation"),
            "sectors": parse_sectors(meta),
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
    cases["diw_notification_date"] = cases["case_num"].map(diw.set_index("casen")["notdate"])

    cases["date"] = pd.NaT
    cases["date_source"] = None
    for col in DATE_COLUMNS:
        fill = cases["date"].isna() & cases[col].notna()
        cases.loc[fill, "date"] = cases.loc[fill, col]
        cases.loc[fill, "date_source"] = col
    cases["date"] = pd.to_datetime(cases["date"])
    cases["year"] = cases["date"].dt.year.astype("Int64")
    cases["n_companies"] = cases["companies"].str.len()
    return cases.sort_values(["date", "case_num"]).reset_index(drop=True), variants


def build_edges(cases: pd.DataFrame) -> pd.DataFrame:
    dated = cases.dropna(subset=["date"])
    edges = dated[["case_id", "date", "year", "companies"]].explode("companies")
    edges = edges.rename(columns={"companies": "company"}).dropna(subset=["company"])
    return edges.reset_index(drop=True)  # parse_title already de-duplicates within a case


def diw_audit(cases: pd.DataFrame, diw: pd.DataFrame) -> dict:
    """Cross-check EC case numbers and EC start dates against DIW (1990-2014)."""
    ec = cases.set_index("case_num")
    ec_start = ec["notification_date"].fillna(ec["initiation_date"])  # EC's own, before DIW fill
    in_ec = diw["casen"].isin(ec.index)
    matched = diw[in_ec].join(ec_start.rename("ec_start"), on="casen")
    gap = (matched["ec_start"] - matched["notdate"]).dt.days.abs()

    ec_window = cases[cases["year"].between(1990, 2014)]
    return {
        "diw_cases": len(diw),
        "diw_missing_from_ec": int((~in_ec).sum()),
        "matched": len(matched),
        "ec_start_missing_filled_from_diw": int(matched["ec_start"].isna().sum()),
        "date_exact": int((gap == 0).sum()),
        "date_within_30d": int((gap <= 30).sum()),
        "date_off_gt_365d": int((gap > 365).sum()),
        "ec_cases_1990_2014": len(ec_window),
        "ec_not_in_diw": int((~ec_window["case_num"].isin(diw["casen"])).sum()),
    }


def outcome_check(cases: pd.DataFrame, diw: pd.DataFrame) -> pd.DataFrame:
    """Cross-tabulate our EC-derived outcome against the DIW outcome (1990-2014)."""
    joined = diw.rename(columns={"outcome": "diw_outcome"}).join(
        cases.set_index("case_num")["outcome"], on="casen", how="inner")
    return pd.crosstab(joined["outcome"], joined["diw_outcome"])


def write_report(cases: pd.DataFrame, edges: pd.DataFrame, audit: dict,
                 outcomes_vs_diw: pd.DataFrame, variants: dict[str, str]) -> str:
    n_pairs = sum(n * (n - 1) // 2 for n in cases["n_companies"])
    per_year = cases.groupby("year").agg(cases=("case_id", "size"),
                                         mean_companies=("n_companies", "mean"))
    per_year.index = per_year.index.astype(str)
    top = edges["company"].value_counts().head(20)
    period = pd.cut(cases["year"].astype(float), [1989, 1999, 2009, 2019, 2026],
                    labels=["1990-99", "2000-09", "2010-19", "2020-26"])
    outcomes = pd.crosstab(cases["outcome"], period, margins=True, margins_name="total")
    agree = sum(outcomes_vs_diw.at[ours, theirs]
                for ours, diw_labels in DIW_OUTCOME_MATCH.items() for theirs in diw_labels
                if ours in outcomes_vs_diw.index and theirs in outcomes_vs_diw.columns)
    agreement = agree / outcomes_vs_diw.to_numpy().sum()
    sample = ", ".join(f"{a} -> {b}" for a, b in sorted(variants.items())[:3])
    lines = [
        "# Data preparation report",
        "",
        "## Cases and graph",
        f"- Merger (M.) cases in export: {len(cases):,}",
        f"- Cases without any date (dropped from edges): {cases['date'].isna().sum():,}",
        f"- Date source used: {cases['date_source'].value_counts().to_dict()}",
        f"- Cases with 0 / 1 / 2+ parsed companies: "
        f"{(cases['n_companies'] == 0).sum():,} / {(cases['n_companies'] == 1).sum():,} / "
        f"{(cases['n_companies'] >= 2).sum():,}",
        f"- Spacing/hyphen spelling variants merged: {len(variants):,} names into "
        f"{len(set(variants.values())):,} (e.g. {sample})",
        f"- Case-company edges: {len(edges):,}",
        f"- Distinct companies: {edges['company'].nunique():,}",
        f"- Within-case company pairs (with repeats): {n_pairs:,}",
        "",
        "## DIW cross-check (1990-2014)",
        *[f"- {k}: {v:,}" for k, v in audit.items()],
        "",
        "## Case outcomes (from EC decision types)",
        f"- Cases with a Phase 2 investigation: {cases['phase2'].sum():,}",
        f"- Cases with remedies: {cases['remedies'].sum():,}",
        "",
        outcomes.to_markdown(),
        "",
        "### EC-derived outcome (rows) vs DIW outcome (columns), 1990-2014",
        f"Agreement: {agreement:.1%} of {outcomes_vs_diw.to_numpy().sum():,} cases "
        "(DIW codes Art. 6(1)(a) 'outside scope' cases as 'ph1 clear').",
        "",
        outcomes_vs_diw.to_markdown(),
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
    diw = load_diw()
    cases, variants = load_cases(aliases, diw)
    edges = build_edges(cases)
    audit = diw_audit(cases, diw)

    cases.to_parquet(PROCESSED / "cases.parquet", index=False)
    edges.to_parquet(PROCESSED / "case_company_edges.parquet", index=False)
    report = write_report(cases, edges, audit, outcome_check(cases, diw), variants)
    (REPORTS / "data_prep_report.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
