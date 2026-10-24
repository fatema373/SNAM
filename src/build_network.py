"""Step 2: build the case-company network and the company co-participation network.

Two companies are linked when they appear in the same merger case. The link carries how
many cases they share (weight) and the year they first appeared together (first_year).

Reads  data/processed/case_company_edges_clean.parquet   (output of clean_data.py)
Writes data/processed/company_nodes.parquet
       data/processed/company_edges.parquet
       data/processed/company_network.graphml   (for Gephi / other tools)
       results/reports/network_report.md
       results/tables/network_snapshots.csv            (cumulative yearly and five-year windows)
"""

from itertools import combinations
from pathlib import Path

import networkx as nx
import pandas as pd
from networkx.algorithms import bipartite
from networkx.algorithms.community import louvain_communities, modularity

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "results" / "reports"
TABLES = ROOT / "results" / "tables"

SEED = 42
BETWEENNESS_SAMPLE = 1000  # sampled source nodes for approximate betweenness
TOP_N = 15
WINDOWS = [(1990, 1994), (1995, 1999), (2000, 2004), (2005, 2009), (2010, 2014),
           (2015, 2019), (2020, 2024), (2025, 2026)]


def company_pairs(edges: pd.DataFrame) -> pd.DataFrame:
    """One row per company pair: weight, first date/year, and the shared case IDs."""
    rows = []
    for case_id, grp in edges.groupby("case_id", sort=False):
        date = grp["date"].iloc[0]
        for a, b in combinations(sorted(grp["company"]), 2):
            rows.append((a, b, case_id, date))
    pairs = pd.DataFrame(rows, columns=["u", "v", "case_id", "date"]).sort_values("date", kind="stable")
    out = pairs.groupby(["u", "v"]).agg(weight=("case_id", "size"), first_date=("date", "min"),
                                        case_ids=("case_id", list)).reset_index()
    out["first_year"] = out["first_date"].dt.year
    return out


def company_table(edges: pd.DataFrame) -> pd.DataFrame:
    return edges.groupby("company").agg(n_cases=("case_id", "nunique"),
                                        first_year=("year", "min"),
                                        last_year=("year", "max")).reset_index()


def projection_graph(nodes: pd.DataFrame, pairs: pd.DataFrame) -> nx.Graph:
    g = nx.Graph()
    for row in nodes.itertuples(index=False):
        g.add_node(row.company, n_cases=int(row.n_cases), first_year=int(row.first_year),
                   last_year=int(row.last_year))
    for row in pairs.itertuples(index=False):
        g.add_edge(row.u, row.v, weight=int(row.weight), first_year=int(row.first_year))
    return g


def bipartite_graph(edges: pd.DataFrame) -> nx.Graph:
    g = nx.Graph()
    g.add_nodes_from(("case", c) for c in edges["case_id"].unique())
    g.add_nodes_from(("company", c) for c in edges["company"].unique())
    g.add_edges_from(zip(zip(["case"] * len(edges), edges["case_id"]),
                         zip(["company"] * len(edges), edges["company"])))
    return g


def snapshot(g: nx.Graph) -> dict:
    """Structural summary of one (sub)graph of the company network."""
    n, m = g.number_of_nodes(), g.number_of_edges()
    comps = list(nx.connected_components(g)) if n else []
    lcc = max(comps, key=len) if comps else set()
    return {
        "companies": n,
        "links": m,
        "density": nx.density(g) if n > 1 else 0.0,
        "mean_degree": 2 * m / n if n else 0.0,
        "isolated": nx.number_of_isolates(g),
        "components": len(comps),
        "lcc_companies": len(lcc),
        "lcc_share": len(lcc) / n if n else 0.0,
        "avg_clustering": nx.average_clustering(g) if n else 0.0,
        "transitivity": nx.transitivity(g) if n else 0.0,
    }


def snapshots(edges: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    years = range(int(edges["year"].min()), int(edges["year"].max()) + 1)
    for kind, spans in (("cumulative", [(years.start, y) for y in years]), ("window", WINDOWS)):
        for lo, hi in spans:
            e = edges[edges["year"].between(lo, hi)]
            # window links: pairs that co-occur in a case inside the window
            if kind == "cumulative":
                p = pairs[pairs["first_year"] <= hi]
            else:
                in_window = set(e["case_id"])
                p = pairs[pairs["case_ids"].map(lambda ids: any(i in in_window for i in ids))]
            g = nx.Graph()
            g.add_nodes_from(e["company"].unique())
            g.add_edges_from(zip(p["u"], p["v"]))
            rows.append({"kind": kind, "start": lo, "end": hi, "cases": e["case_id"].nunique(),
                         **snapshot(g)})
    return pd.DataFrame(rows)


def centrality_table(g: nx.Graph, lcc: nx.Graph) -> pd.DataFrame:
    degree = dict(g.degree())
    strength = dict(g.degree(weight="weight"))
    betweenness = nx.betweenness_centrality(lcc, k=min(BETWEENNESS_SAMPLE, len(lcc)), seed=SEED)
    return pd.DataFrame({
        "company": list(g.nodes),
        "degree": [degree[c] for c in g.nodes],
        "weighted_degree": [strength[c] for c in g.nodes],
        "betweenness": [betweenness.get(c, 0.0) for c in g.nodes],
    })


def main():
    edges = pd.read_parquet(PROCESSED / "case_company_edges_clean.parquet")
    nodes = company_table(edges)
    pairs = company_pairs(edges)
    g = projection_graph(nodes, pairs)
    b = bipartite_graph(edges)

    # Bipartite (case-company) graph
    b_comps = list(nx.connected_components(b))
    b_lcc = max(b_comps, key=len)
    case_nodes = {n for n in b if n[0] == "case"}
    assert bipartite.is_bipartite(b)

    # Company projection
    comps = sorted(nx.connected_components(g), key=len, reverse=True)
    lcc = g.subgraph(comps[0]).copy()
    whole = snapshot(g)
    assortativity = nx.degree_assortativity_coefficient(g)
    diameter = nx.approximation.diameter(lcc, seed=SEED)

    # Louvain iterates over sets of node names, and Python randomises string hashes in every run,
    # so the seed alone does not fix the result: run it on integer labels (names sorted) instead
    # (built canonically: names sorted, edges added in sorted order, so every script gets the same graph)
    names = sorted(lcc)
    index = {name: i for i, name in enumerate(names)}
    lcc_int = nx.Graph()
    lcc_int.add_nodes_from(range(len(names)))
    lcc_int.add_weighted_edges_from(sorted((min(index[u], index[v]), max(index[u], index[v]), d["weight"])
                                           for u, v, d in lcc.edges(data=True)))
    communities = [{names[i] for i in group}
                   for group in louvain_communities(lcc_int, weight="weight", seed=SEED)]
    communities = sorted(communities, key=lambda g: (-len(g), min(g)))  # ties broken by name
    lcc_modularity = modularity(lcc, communities, weight="weight")
    community_of = {c: i for i, members in enumerate(communities) for c in members}

    cent = centrality_table(g, lcc)
    cent["component"] = cent["company"].map({c: i for i, comp in enumerate(comps) for c in comp})
    cent["community"] = cent["company"].map(community_of).astype("Int64")  # LCC only
    company_nodes = nodes.merge(cent, on="company")

    # Node attributes for the GraphML export (community -1 = outside the largest component)
    nx.set_node_attributes(g, {c: community_of.get(c, -1) for c in g.nodes}, "community")
    nx.set_node_attributes(g, {c: i for i, comp in enumerate(comps) for c in comp}, "component")

    snaps = snapshots(edges, pairs)

    PROCESSED.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    company_nodes.to_parquet(PROCESSED / "company_nodes.parquet", index=False)
    pairs.to_parquet(PROCESSED / "company_edges.parquet", index=False)
    nx.write_graphml(g, PROCESSED / "company_network.graphml")
    snaps.to_csv(TABLES / "network_snapshots.csv", index=False)

    degrees = pd.Series(dict(g.degree()))
    weights = pairs["weight"]
    top = lambda col: company_nodes.nlargest(TOP_N, col)[["company", "n_cases", "degree",  # noqa: E731
                                                          "weighted_degree", "betweenness"]]
    comm_rows = []
    for i, members in enumerate(communities[:10]):
        biggest = company_nodes[company_nodes["company"].isin(members)].nlargest(5, "degree")
        comm_rows.append({"community": i, "companies": len(members),
                          "largest members (by degree)": ", ".join(biggest["company"])})

    fmt = {"density": ".2e", "lcc_share": ".3f", "avg_clustering": ".3f", "transitivity": ".3f",
           "mean_degree": ".2f"}
    shown = snaps.copy()
    for col, f in fmt.items():
        shown[col] = shown[col].map(lambda x, f=f: format(x, f))
    report = "\n".join([
        "# Company network",
        "",
        "Two companies are linked when they appear in the same EC merger case.",
        "",
        "## Case-company (bipartite) graph",
        f"- Case nodes: {len(case_nodes):,}",
        f"- Company nodes: {b.number_of_nodes() - len(case_nodes):,}",
        f"- Participation edges: {b.number_of_edges():,}",
        f"- Connected components: {len(b_comps):,}",
        f"- Largest component: {len(b_lcc):,} nodes ({len(b_lcc) / b.number_of_nodes():.1%} of case and company nodes)",
        "",
        "## Company co-participation network (projection)",
        f"- Companies (nodes): {whole['companies']:,}",
        f"- Links (distinct company pairs): {whole['links']:,}",
        f"- Links shared in 2+ cases: {(weights >= 2).sum():,} (max {weights.max()} cases)",
        f"- Density: {whole['density']:.2e}",
        f"- Mean degree: {whole['mean_degree']:.2f} (median {degrees.median():.0f}, max {degrees.max()})",
        f"- Isolated companies (only in single-company cases): {whole['isolated']:,}",
        f"- Connected components: {whole['components']:,}",
        f"- Largest component: {whole['lcc_companies']:,} companies ({whole['lcc_share']:.1%})",
        f"- Second largest component: {len(comps[1]):,} companies",
        f"- Average clustering coefficient: {whole['avg_clustering']:.3f}",
        f"- Transitivity (global clustering): {whole['transitivity']:.3f}",
        f"- Degree assortativity: {assortativity:.3f}",
        f"- Diameter of largest component (approximate lower bound): {diameter}",
        "",
        "## Communities (Louvain, weighted, largest component)",
        f"- Communities: {len(communities):,}",
        f"- Modularity: {lcc_modularity:.3f}",
        f"- Seed: {SEED}",
        "",
        pd.DataFrame(comm_rows).to_markdown(index=False),
        "",
        f"## Top {TOP_N} companies by degree",
        top("degree").to_markdown(index=False, floatfmt=".4f"),
        "",
        f"## Top {TOP_N} companies by betweenness (approximate, {BETWEENNESS_SAMPLE} sampled sources, largest component)",
        top("betweenness").to_markdown(index=False, floatfmt=".4f"),
        "",
        "## Snapshots",
        "Cumulative: all cases from 1990 up to the end year. Window: cases inside the five-year window only.",
        "2026 is a partial year.",
        "",
        shown.to_markdown(index=False),
        "",
    ])
    (REPORTS / "network_report.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
