"""Step 4: sensitivity check against the legacy CVC/KKR token-deletion rule.

CVC and KKR are investment firms. The main analysis keeps their participant names intact.
The legacy rule rewrites names as well as dropping CVC/KKR-only labels, so this is a
comparison of preprocessing rules, not a clean exclusion of resolved investment firms.

Reads  data/processed/cases.parquet, config/cleaning_aliases.csv
Writes results/tables/robustness_cvc_kkr.csv          (key numbers, both networks)
       results/tables/r8_single_company_cases.csv     (cases left with one company without CVC/KKR)
       results/reports/robustness_report.md
"""

from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from networkx.algorithms.community import louvain_communities, modularity

import clean_data
import feasibility

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "results" / "reports"
TABLES = ROOT / "results" / "tables"

SEED = 42
PATH_SOURCES = 500        # sampled BFS sources for the average shortest path
BETWEENNESS_SAMPLE = 500  # sampled sources for approximate betweenness


def key_numbers(pairs: pd.DataFrame, nodes: pd.DataFrame, edges: pd.DataFrame) -> dict:
    g = nx.Graph()
    g.add_nodes_from(sorted(nodes["company"]))
    g.add_weighted_edges_from(sorted(zip(pairs["u"], pairs["v"], pairs["weight"])))
    deg = pd.Series(dict(g.degree()))
    top = deg.sort_values(ascending=False, kind="stable")
    comps = sorted(nx.connected_components(g), key=len, reverse=True)
    names = sorted(comps[0])

    # average shortest path from a seeded sample of sources in the giant component
    lcc = g.subgraph(names)
    sources = np.random.default_rng(SEED).choice(names, size=min(PATH_SOURCES, len(names)), replace=False)
    total = count = 0
    for s in sources:
        lengths = nx.single_source_shortest_path_length(lcc, s)
        total += sum(lengths.values())
        count += len(lengths) - 1

    # Louvain on integer labels so the result does not depend on string hashing (as in build_network.py)
    index = {name: i for i, name in enumerate(names)}
    lcc_int = nx.Graph()
    lcc_int.add_nodes_from(range(len(names)))
    lcc_int.add_weighted_edges_from(sorted((min(index[u], index[v]), max(index[u], index[v]), d["weight"])
                                           for u, v, d in lcc.edges(data=True)))
    groups = louvain_communities(lcc_int, weight="weight", seed=SEED)
    q = modularity(lcc_int, groups, weight="weight")

    btw = pd.Series(nx.betweenness_centrality(g, k=BETWEENNESS_SAMPLE, normalized=True, seed=SEED))
    feas = feasibility.summarise(feasibility.feasibility_table(edges))
    return {
        "companies": g.number_of_nodes(),
        "links": g.number_of_edges(),
        "case-company rows": len(edges),
        "mean degree": round(deg.mean(), 2),
        "max degree": f"{top.iloc[0]} ({top.index[0]})",
        "average clustering": round(nx.average_clustering(g), 3),
        "transitivity": round(nx.transitivity(g), 3),
        "components": len(comps),
        "giant component share": round(len(names) / g.number_of_nodes(), 3),
        "average shortest path (giant component)": round(total / count, 2),
        "communities (Louvain)": len(groups),
        "modularity": round(q, 3),
        "top 3 brokers (betweenness)": ", ".join(btw.sort_values(ascending=False, kind="stable").index[:3]),
        "coverage of new pairs 1991-2026 (2026 partial)": round(feas["pooled coverage, all available target years"], 3),
        "coverage of new pairs 1991-2025 (complete years)": round(feas["pooled coverage, all complete target years"], 3),
        "positives in 2025": feas["positives in 2025 (complete year)"],
        "positives in 2026 (partial)": feas["positives in 2026 (partial year)"],
        "positives sharing a neighbour (1991-2026)": round(feas["pooled common-neighbour share, all available target years"], 3),
        "positives in the same component (1991-2026)": round(feas["pooled same-component share, all available target years"], 3),
        "positives involving a hub (1991-2026)": round(feas[f"pooled hub share (>= {feasibility.HUB_CASES} prior cases), all available target years"], 3),
    }


def main():
    raw = pd.read_parquet(PROCESSED / "cases.parquet")
    aliases = pd.read_csv(clean_data.ALIASES).set_index("variant")["canonical"].to_dict()

    results, cleaned = {}, {}
    for label, remove in [("intact participant names (main)", False),
                          ("legacy R8 token deletion (sensitivity)", True)]:
        cases, _, _ = clean_data.clean_cases(raw, aliases, remove_cvc_kkr=remove)
        edges, pairs, nodes = clean_data.build_tables(cases)
        results[label] = key_numbers(pairs, nodes, edges)
        cleaned[remove] = cases.set_index("case_id")
    table = pd.DataFrame(results)
    table.index.name = "measure"

    # cases that keep only one company once CVC/KKR are removed (their only partner was CVC or KKR)
    full, reduced = cleaned[False], cleaned[True]
    single = reduced[(reduced["n_companies"] == 1) & (full.loc[reduced.index, "n_companies"] >= 2)]
    single = pd.DataFrame({
        "year": single["year"], "title": single["title"],
        "removed": [", ".join(n for n in full.at[c, "companies"] if n not in single.at[c, "companies"])
                    for c in single.index],
        "left": single["companies"].str[0],
    }).sort_values(["year"], kind="stable").reset_index()

    REPORTS.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLES / "robustness_cvc_kkr.csv")
    single.to_csv(TABLES / "r8_single_company_cases.csv", index=False)
    report = "\n".join([
        "# Sensitivity to the legacy CVC/KKR preprocessing rule",
        "",
        "The main analysis preserves CVC/KKR participant names. The legacy comparison drops CVC/KKR-only",
        "labels and deletes these tokens inside other names. This changes identities; it is not a resolved-entity exclusion.",
        "Structural measures use 1990-2026 (2026 partial); prediction counts start in 1991 with 1990 as history.",
        f"Average path from {PATH_SOURCES} sampled sources and betweenness from {BETWEENNESS_SAMPLE}, seed {SEED}.",
        "",
        table.to_markdown(),
        "",
        f"Under legacy R8, {len(single)} cases are left with a single participant "
        "(listed in results/tables/r8_single_company_cases.csv).",
        "",
    ])
    (REPORTS / "robustness_report.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
