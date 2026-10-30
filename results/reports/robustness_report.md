# Sensitivity to the legacy CVC/KKR preprocessing rule

The main analysis preserves CVC/KKR participant names. The legacy comparison drops CVC/KKR-only
labels and deletes these tokens inside other names. This changes identities; it is not a resolved-entity exclusion.
Structural measures use 1990-2026 (2026 partial); prediction counts start in 1991 with 1990 as history.
Average path from 500 sampled sources and betweenness from 500, seed 42.

| measure                                          | intact participant names (main)   | legacy R8 token deletion (sensitivity)   |
|:-------------------------------------------------|:----------------------------------|:-----------------------------------------|
| companies                                        | 14072                             | 14066                                    |
| links                                            | 20146                             | 19748                                    |
| case-company rows                                | 25110                             | 24835                                    |
| mean degree                                      | 2.86                              | 2.81                                     |
| max degree                                       | 202 (KKR)                         | 180 (GOLDMAN SACHS)                      |
| average clustering                               | 0.458                             | 0.449                                    |
| transitivity                                     | 0.092                             | 0.105                                    |
| components                                       | 1533                              | 1659                                     |
| giant component share                            | 0.703                             | 0.688                                    |
| average shortest path (giant component)          | 6.26                              | 6.23                                     |
| communities (Louvain)                            | 70                                | 66                                       |
| modularity                                       | 0.841                             | 0.848                                    |
| top 3 brokers (betweenness)                      | GOLDMAN SACHS, KKR, CVC           | GOLDMAN SACHS, BLACKSTONE, MACQUARIE     |
| coverage of new pairs 1991-2026 (2026 partial)   | 0.134                             | 0.13                                     |
| coverage of new pairs 1991-2025 (complete years) | 0.132                             | 0.129                                    |
| positives in 2025                                | 157                               | 150                                      |
| positives in 2026 (partial)                      | 95                                | 89                                       |
| positives sharing a neighbour (1991-2026)        | 0.105                             | 0.093                                    |
| positives in the same component (1991-2026)      | 0.617                             | 0.599                                    |
| positives involving a hub (1991-2026)            | 0.433                             | 0.41                                     |

Under legacy R8, 137 cases are left with a single participant (listed in results/tables/r8_single_company_cases.csv).
