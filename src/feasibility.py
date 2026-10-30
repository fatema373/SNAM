"""Step 3: is next-year first-time pair prediction feasible on this data?

For each year-end cutoff Y, using only cases dated <= Y as history, look at the
company pairs that first appear together in a case during year Y+1 and report:
  - how many are new pairs, and how many have both companies already seen (positives)
  - coverage: positives / all new pairs
  - size of the candidate set (seen-company pairs never linked before) and base rate
  - how many positives are reachable by structure: same component, common neighbour
  - how many positives involve a hub company (>= HUB_CASES prior cases)

Reads  data/processed/case_company_edges_clean.parquet   (output of clean_data.py)
Writes results/tables/feasibility_by_year.csv, results/reports/feasibility_report.md
"""

from collections import defaultdict
from itertools import combinations
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
EDGES = ROOT / "data" / "processed" / "case_company_edges_clean.parquet"
REPORTS = ROOT / "results" / "reports"
TABLES = ROOT / "results" / "tables"

FIRST_HISTORY_YEAR = 1990  # initial history; first prediction target is 1991
LAST_COMPLETE_YEAR = 2025  # 2026 is partial; reported but flagged
HUB_CASES = 10


class UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        self.parent[self.find(a)] = self.find(b)


def case_pairs(companies: list[str]) -> list[tuple[str, str]]:
    return list(combinations(sorted(companies), 2))


def feasibility_table(edges: pd.DataFrame) -> pd.DataFrame:
    """One row per target year: new pairs, positives and how reachable the positives are."""
    by_year = {
        year: grp.groupby("case_id")["company"].apply(list).tolist()
        for year, grp in edges.groupby("year")
    }
    years = sorted(by_year)

    seen: set[str] = set()
    linked: set[tuple[str, str]] = set()
    neighbours: dict[str, set[str]] = defaultdict(set)
    n_cases: dict[str, int] = defaultdict(int)
    components = UnionFind()

    def add_year(year):
        for companies in by_year.get(year, []):
            seen.update(companies)
            for c in companies:
                n_cases[c] += 1
                components.find(c)
            for a, b in case_pairs(companies):
                linked.add((a, b))
                neighbours[a].add(b)
                neighbours[b].add(a)
                components.union(a, b)

    rows = []
    for cutoff in range(years[0], years[-1]):
        add_year(cutoff)
        if cutoff < FIRST_HISTORY_YEAR:
            continue
        target = {p for companies in by_year.get(cutoff + 1, []) for p in case_pairs(companies)}
        new = target - linked
        positives = [(a, b) for a, b in new if a in seen and b in seen]
        n_one_seen = sum((a in seen) != (b in seen) for a, b in new)

        n_seen = len(seen)
        candidates = n_seen * (n_seen - 1) // 2 - len(linked)
        n_pos = len(positives)
        same_comp = sum(components.find(a) == components.find(b) for a, b in positives)
        common_nb = sum(bool(neighbours[a] & neighbours[b]) for a, b in positives)
        hub = sum(max(n_cases[a], n_cases[b]) >= HUB_CASES for a, b in positives)

        rows.append({
            "cutoff": cutoff,
            "target_year": cutoff + 1,
            "partial_year": cutoff + 1 > LAST_COMPLETE_YEAR,
            "seen_companies": n_seen,
            "linked_pairs": len(linked),
            "candidates": candidates,
            "target_pairs": len(target),
            "repeat_pairs": len(target) - len(new),
            "new_pairs": len(new),
            "positives": n_pos,
            "new_one_seen": n_one_seen,
            "new_none_seen": len(new) - n_pos - n_one_seen,
            "coverage": n_pos / len(new) if new else float("nan"),
            "base_rate": n_pos / candidates if candidates else float("nan"),
            "pos_same_component": same_comp / n_pos if n_pos else float("nan"),
            "pos_common_neighbour": common_nb / n_pos if n_pos else float("nan"),
            "pos_with_hub": hub / n_pos if n_pos else float("nan"),
        })

    return pd.DataFrame(rows)


def summarise(table: pd.DataFrame) -> dict:
    """Summarise the whole available history, distinguishing partial target years.

    A partial final year is included in available-period totals, but never treated
    as a complete year's observation. Rates are pooled counts, not yearly means.
    """
    complete = table[~table["partial_year"]]
    summary = {}
    for label, subset in [("all available target years", table),
                          ("all complete target years", complete)]:
        positives = int(subset["positives"].sum())
        new_pairs = int(subset["new_pairs"].sum())
        summary[f"positives, {label}"] = positives
        summary[f"new pairs, {label}"] = new_pairs
        summary[f"repeat pair-year occurrences, {label}"] = int(subset["repeat_pairs"].sum())
        summary[f"pooled coverage, {label}"] = positives / new_pairs if new_pairs else float("nan")
        for column, description in [
            ("pos_common_neighbour", "common-neighbour share"),
            ("pos_same_component", "same-component share"),
            ("pos_with_hub", f"hub share (>= {HUB_CASES} prior cases)"),
        ]:
            summary[f"pooled {description}, {label}"] = (
                (subset[column] * subset["positives"]).sum() / positives
                if positives else float("nan"))
    for row in table.itertuples(index=False):
        if row.partial_year or row.target_year == LAST_COMPLETE_YEAR:
            status = "partial year" if row.partial_year else "complete year"
            summary[f"positives in {row.target_year} ({status})"] = int(row.positives)
            summary[f"candidates at {row.cutoff} cutoff"] = int(row.candidates)
    return summary


def main():
    table = feasibility_table(pd.read_parquet(EDGES))
    REPORTS.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLES / "feasibility_by_year.csv", index=False)
    summary = summarise(table)

    shown = table[["target_year", "partial_year", "seen_companies", "candidates", "new_pairs", "repeat_pairs", "positives",
                   "coverage", "base_rate", "pos_same_component", "pos_common_neighbour",
                   "pos_with_hub"]]
    report = "\n".join([
        "# Feasibility of next-year first-time pair prediction",
        "",
        "Positives = pairs first co-participating in the target year where both companies",
        "appeared in some case up to the cutoff. Coverage = positives / all new pairs.",
        "History starts in 1990; target years run from 1991 through 2026. Target year 2026 is partial.",
        "Available-period totals include 2026; complete-period totals stop at 2025.",
        "Repeat pairs are shown separately and are not first-time positives. This feasibility step counts events; it does not train a model.",
        "",
        "## Summary",
        *[f"- {k}: {v:,.3f}" if isinstance(v, float) else f"- {k}: {v:,}" for k, v in summary.items()],
        "",
        "## By year",
        shown.to_markdown(index=False, floatfmt=(".0f", "", ",.0f", ",.0f", ",.0f", ",.0f", ",.0f",
                                                 ".3f", ".2e", ".3f", ".3f", ".3f")),
        "",
    ])
    (REPORTS / "feasibility_report.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
