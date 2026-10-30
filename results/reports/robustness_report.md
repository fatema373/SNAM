# Sensitivity to resolved CVC/KKR exclusion

The main analysis excludes only whole canonical identities listed in config/excluded_participants.csv.
The comparison retains them. Neither rule rewrites compound names or drops their cases.
Structural measures use 1990-2026 (2026 partial); prediction counts start in 1991 with 1990 as history.
Average path from 500 sampled sources and betweenness from 500, seed 42.

| measure                                          | intact participants (comparison)   | resolved CVC/KKR exclusion (main)   |
|:-------------------------------------------------|:-----------------------------------|:------------------------------------|
| companies                                        | 14885                              | 14878                               |
| links                                            | 23275                              | 22835                               |
| case-company rows                                | 26241                              | 25944                               |
| mean degree                                      | 3.13                               | 3.07                                |
| max degree                                       | 209 (CVC)                          | 201 (GOLDMAN SACHS)                 |
| average clustering                               | 0.523                              | 0.514                               |
| transitivity                                     | 0.11                               | 0.125                               |
| components                                       | 1446                               | 1579                                |
| giant component share                            | 0.727                              | 0.712                               |
| average shortest path (giant component)          | 5.99                               | 6.16                                |
| communities (Louvain)                            | 75                                 | 68                                  |
| modularity                                       | 0.844                              | 0.851                               |
| top 3 brokers (betweenness)                      | KKR, GOLDMAN SACHS, CVC            | GOLDMAN SACHS, CARLYLE, BLACKSTONE  |
| coverage of new pairs 1991-2026 (2026 partial)   | 0.124                              | 0.121                               |
| coverage of new pairs 1991-2025 (complete years) | 0.123                              | 0.119                               |
| positives in 2025                                | 158                                | 151                                 |
| positives in 2026 (partial)                      | 97                                 | 92                                  |
| positives sharing a neighbour (1991-2026)        | 0.111                              | 0.098                               |
| positives in the same component (1991-2026)      | 0.645                              | 0.625                               |
| positives involving a hub (1991-2026)            | 0.422                              | 0.4                                 |

Under resolved exclusion, 144 cases are left with a single participant (listed in results/tables/r8_single_company_cases.csv).
