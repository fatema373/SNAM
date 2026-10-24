# Robustness check: with and without CVC and KKR

The main analysis removes CVC and KKR (rule R8): a company named only CVC or KKR leaves every
case, and the word is deleted from other names. The comparison keeps them; same cleaning otherwise.
Average path from 500 sampled sources and betweenness from 500, seed 42.

| measure                                 | without CVC and KKR (main)           | with CVC and KKR        |
|:----------------------------------------|:-------------------------------------|:------------------------|
| companies                               | 14067                                | 14073                   |
| links                                   | 19752                                | 20150                   |
| case-company rows                       | 24837                                | 25112                   |
| mean degree                             | 2.81                                 | 2.86                    |
| max degree                              | 180 (GOLDMAN SACHS)                  | 202 (KKR)               |
| average clustering                      | 0.449                                | 0.458                   |
| transitivity                            | 0.105                                | 0.092                   |
| components                              | 1659                                 | 1533                    |
| giant component share                   | 0.688                                | 0.703                   |
| average shortest path (giant component) | 6.21                                 | 6.24                    |
| communities (Louvain)                   | 68                                   | 67                      |
| modularity                              | 0.848                                | 0.842                   |
| top 3 brokers (betweenness)             | GOLDMAN SACHS, BLACKSTONE, MACQUARIE | KKR, GOLDMAN SACHS, CVC |
| coverage of new pairs 2015-2025         | 0.154                                | 0.157                   |
| positives in 2025                       | 150                                  | 157                     |
| positives sharing a neighbour           | 0.121                                | 0.137                   |
| positives in the same component         | 0.727                                | 0.745                   |
| positives involving a hub               | 0.504                                | 0.525                   |

Without CVC and KKR, 137 cases are left with a single company (listed in results/tables/r8_single_company_cases.csv).
