# Robustness check: without CVC and KKR

The main analysis keeps CVC and KKR. Rule R8 removes them: a company named only CVC or KKR
leaves every case, and the word is deleted from other names. Same cleaning otherwise.
Average path from 500 sampled sources and betweenness from 500, seed 42.

| measure                                 | with CVC and KKR (main)   | without CVC and KKR (R8)           |
|:----------------------------------------|:--------------------------|:-----------------------------------|
| companies                               | 14251                     | 14245                              |
| links                                   | 20423                     | 20024                              |
| case-company rows                       | 25455                     | 25179                              |
| mean degree                             | 2.87                      | 2.81                               |
| max degree                              | 202 (KKR)                 | 180 (GOLDMAN SACHS)                |
| average clustering                      | 0.457                     | 0.448                              |
| transitivity                            | 0.092                     | 0.105                              |
| components                              | 1551                      | 1678                               |
| giant component share                   | 0.703                     | 0.687                              |
| average shortest path (giant component) | 6.11                      | 6.38                               |
| communities (Louvain)                   | 66                        | 67                                 |
| modularity                              | 0.841                     | 0.848                              |
| top 3 brokers (betweenness)             | CVC, GOLDMAN SACHS, KKR   | GOLDMAN SACHS, BLACKSTONE, CARLYLE |
| coverage of new pairs 2015-2025         | 0.157                     | 0.154                              |
| positives in 2025                       | 153                       | 146                                |
| positives sharing a neighbour           | 0.135                     | 0.119                              |
| positives in the same component         | 0.75                      | 0.732                              |
| positives involving a hub               | 0.527                     | 0.506                              |

Without CVC and KKR, 138 cases are left with a single company (listed in results/tables/r8_single_company_cases.csv).
