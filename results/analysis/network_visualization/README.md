# Company co-participation network visualization

The executed notebook is `notebooks/network_visualization.ipynb`. PNG and SVG exports are available for 1990–2025 and 1990–2026 (partial final year).

The left panel shows every participant label and every observed edge. The colored group is the largest connected component; gray groups are smaller components packed for readability. Each edge means at least one shared case. A multi-party case creates all pairwise links. Neither edge direction nor acquisition roles are inferred.

Color indicates weighted Louvain structural communities, not industries. Dot size increases with distinct-partner count. Positions have no geographic or temporal meaning. The right panel shows KKR, the highest-degree label, with every direct neighbor and all observed edges among them. Its thicker lines indicate more shared cases. It is a selected neighborhood, not the full graph.

Through 2025: 13,833 labels, 19,664 links, 1,534 connected components, largest component 9,642 labels, 37 isolates, density 0.0206%. The KKR neighborhood has 197 labels and 343 links.

Including partial 2026: 14,072 labels, 20,146 links, 1,533 connected components, largest component 9,891 labels, 37 isolates, density 0.0203%.

These graphs accumulate decades of events. Their cumulative density must not be confused with next-year positive-label prevalence. Participant identities, asset-like labels and initiation-date limitations remain unchanged. Source hashes and canonical snapshot counts were checked. Both PNGs were visually inspected.
