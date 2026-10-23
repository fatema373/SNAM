# Company network

Two companies are linked when they appear in the same EC merger case.

## Case-company (bipartite) graph
- Case nodes: 10,311
- Company nodes: 14,225
- Participation edges: 25,455
- Connected components: 1,548
- Largest component: 18,186 nodes (74.1% of case and company nodes)

## Company co-participation network (projection)
- Companies (nodes): 14,225
- Links (distinct company pairs): 20,407
- Links shared in 2+ cases: 850 (max 22 cases)
- Density: 2.02e-04
- Mean degree: 2.87 (median 2, max 208)
- Isolated companies (only in single-company cases): 38
- Connected components: 1,548
- Largest component: 9,985 companies (70.2%)
- Second largest component: 19 companies
- Average clustering coefficient: 0.458
- Transitivity (global clustering): 0.088
- Degree assortativity: -0.036
- Diameter of largest component (approximate lower bound): 22

## Communities (Louvain, weighted, largest component)
- Communities: 67
- Modularity: 0.839
- Seed: 42

|   community |   companies | largest members (by degree)                                        |
|------------:|------------:|:-------------------------------------------------------------------|
|           0 |         460 | CDC, EDF, ENGIE, AXA, BNP PARIBAS                                  |
|           1 |         348 | ALLIANZ, CPPIB, OTPP, APG, BCI                                     |
|           2 |         319 | BLACKSTONE, CDPQ, SWISS LIFE, VISTA, DIGITALBRIDGE                 |
|           3 |         304 | CVC, CINVEN, PAI, CANDOVER, GBL                                    |
|           4 |         297 | ADVENT, BAIN CAPITAL, EURAZEO, EFMS, HG                            |
|           5 |         297 | WARBURG PINCUS, SANTANDER, BANCO SANTANDER, CREDIT AGRICOLE, AEGON |
|           6 |         292 | KKR, TELEFONICA, TRITON, VODAFONE, LIBERTY GLOBAL                  |
|           7 |         282 | CARLYLE, TA ASSOCIATES, HPS, MDP, GTCR                             |
|           8 |         271 | GOLDMAN SACHS, DEUTSCHE BANK, BARCLAYS, CERBERUS, LONE STAR        |
|           9 |         219 | BP, ENI, TOTAL, OMV, CEPSA                                         |

## Top 15 companies by degree
| company       |   n_cases |   degree |   weighted_degree |   betweenness |
|:--------------|----------:|---------:|------------------:|--------------:|
| CVC           |       155 |      208 |               234 |        0.1011 |
| KKR           |       135 |      204 |               220 |        0.1357 |
| GOLDMAN SACHS |       108 |      181 |               215 |        0.1116 |
| BLACKSTONE    |        92 |      152 |               169 |        0.0849 |
| CARLYLE       |        97 |      142 |               160 |        0.0731 |
| MACQUARIE     |        72 |      135 |               163 |        0.0574 |
| APOLLO        |        92 |      121 |               128 |        0.0420 |
| ADVENT        |        76 |      100 |               110 |        0.0308 |
| SIEMENS       |        68 |      100 |               105 |        0.0602 |
| ALLIANZ       |        57 |       96 |               108 |        0.0471 |
| CINVEN        |        72 |       95 |               114 |        0.0282 |
| BAIN CAPITAL  |        70 |       94 |               103 |        0.0271 |
| MITSUI        |        49 |       91 |                96 |        0.0347 |
| CPPIB         |        45 |       90 |               103 |        0.0444 |
| TPG           |        49 |       89 |                96 |        0.0324 |

## Top 15 companies by betweenness (approximate, 1000 sampled sources, largest component)
| company       |   n_cases |   degree |   weighted_degree |   betweenness |
|:--------------|----------:|---------:|------------------:|--------------:|
| KKR           |       135 |      204 |               220 |        0.1357 |
| GOLDMAN SACHS |       108 |      181 |               215 |        0.1116 |
| CVC           |       155 |      208 |               234 |        0.1011 |
| BLACKSTONE    |        92 |      152 |               169 |        0.0849 |
| CARLYLE       |        97 |      142 |               160 |        0.0731 |
| SIEMENS       |        68 |      100 |               105 |        0.0602 |
| MACQUARIE     |        72 |      135 |               163 |        0.0574 |
| ALLIANZ       |        57 |       96 |               108 |        0.0471 |
| CPPIB         |        45 |       90 |               103 |        0.0444 |
| PAI           |        61 |       79 |                85 |        0.0434 |
| 3I            |        48 |       80 |                84 |        0.0421 |
| APOLLO        |        92 |      121 |               128 |        0.0420 |
| PERMIRA       |        42 |       79 |                82 |        0.0419 |
| BROOKFIELD    |        49 |       79 |                90 |        0.0393 |
| MITSUBISHI    |        50 |       85 |                97 |        0.0378 |

## Snapshots
Cumulative: all cases from 1990 up to the end year. Window: cases inside the five-year window only.
2026 is a partial year.

| kind       |   start |   end |   cases |   companies |   links |   density |   mean_degree |   isolated |   components |   lcc_companies |   lcc_share |   avg_clustering |   transitivity |
|:-----------|--------:|------:|--------:|------------:|--------:|----------:|--------------:|-----------:|-------------:|----------------:|------------:|-----------------:|---------------:|
| cumulative |    1990 |  1990 |      11 |          22 |      11 |  0.0476   |          1    |          0 |           11 |               2 |       0.091 |            0     |          0     |
| cumulative |    1990 |  1991 |      75 |         141 |      88 |  0.00892  |          1.25 |          3 |           62 |               6 |       0.043 |            0.14  |          0.6   |
| cumulative |    1990 |  1992 |     134 |         245 |     159 |  0.00532  |          1.3  |          4 |          102 |               8 |       0.033 |            0.155 |          0.515 |
| cumulative |    1990 |  1993 |     193 |         352 |     248 |  0.00401  |          1.41 |          4 |          138 |              11 |       0.031 |            0.203 |          0.533 |
| cumulative |    1990 |  1994 |     288 |         498 |     362 |  0.00293  |          1.45 |          7 |          188 |              16 |       0.032 |            0.209 |          0.524 |
| cumulative |    1990 |  1995 |     398 |         666 |     489 |  0.00221  |          1.47 |         13 |          245 |              22 |       0.033 |            0.2   |          0.454 |
| cumulative |    1990 |  1996 |     529 |         852 |     644 |  0.00178  |          1.51 |         22 |          296 |              57 |       0.067 |            0.197 |          0.393 |
| cumulative |    1990 |  1997 |     698 |        1108 |     901 |  0.00147  |          1.63 |         28 |          351 |              93 |       0.084 |            0.226 |          0.345 |
| cumulative |    1990 |  1998 |     920 |        1416 |    1225 |  0.00122  |          1.73 |         32 |          402 |             137 |       0.097 |            0.242 |          0.317 |
| cumulative |    1990 |  1999 |    1200 |        1788 |    1597 |  0.001    |          1.79 |         36 |          464 |             367 |       0.205 |            0.24  |          0.264 |
| cumulative |    1990 |  2000 |    1529 |        2255 |    2209 |  0.000869 |          1.96 |         37 |          511 |             695 |       0.308 |            0.278 |          0.255 |
| cumulative |    1990 |  2001 |    1866 |        2706 |    2751 |  0.000752 |          2.03 |         39 |          556 |            1062 |       0.392 |            0.294 |          0.234 |
| cumulative |    1990 |  2002 |    2143 |        3101 |    3222 |  0.00067  |          2.08 |         39 |          615 |            1251 |       0.403 |            0.305 |          0.222 |
| cumulative |    1990 |  2003 |    2355 |        3391 |    3585 |  0.000624 |          2.11 |         39 |          648 |            1477 |       0.436 |            0.312 |          0.212 |
| cumulative |    1990 |  2004 |    2606 |        3714 |    4031 |  0.000585 |          2.17 |         38 |          659 |            1783 |       0.48  |            0.324 |          0.199 |
| cumulative |    1990 |  2005 |    2937 |        4135 |    4573 |  0.000535 |          2.21 |         38 |          696 |            2135 |       0.516 |            0.322 |          0.179 |
| cumulative |    1990 |  2006 |    3306 |        4613 |    5212 |  0.00049  |          2.26 |         38 |          739 |            2556 |       0.554 |            0.331 |          0.163 |
| cumulative |    1990 |  2007 |    3711 |        5116 |    5850 |  0.000447 |          2.29 |         38 |          794 |            2932 |       0.573 |            0.329 |          0.148 |
| cumulative |    1990 |  2008 |    4070 |        5593 |    6472 |  0.000414 |          2.31 |         40 |          845 |            3321 |       0.594 |            0.333 |          0.145 |
| cumulative |    1990 |  2009 |    4336 |        5972 |    6991 |  0.000392 |          2.34 |         40 |          895 |            3541 |       0.593 |            0.345 |          0.145 |
| cumulative |    1990 |  2010 |    4616 |        6357 |    7520 |  0.000372 |          2.37 |         39 |          931 |            3813 |       0.6   |            0.353 |          0.143 |
| cumulative |    1990 |  2011 |    4935 |        6827 |    8228 |  0.000353 |          2.41 |         39 |          980 |            4141 |       0.607 |            0.364 |          0.144 |
| cumulative |    1990 |  2012 |    5230 |        7275 |    8839 |  0.000334 |          2.43 |         40 |         1043 |            4436 |       0.61  |            0.373 |          0.143 |
| cumulative |    1990 |  2013 |    5514 |        7692 |    9438 |  0.000319 |          2.45 |         40 |         1083 |            4783 |       0.622 |            0.382 |          0.136 |
| cumulative |    1990 |  2014 |    5828 |        8140 |   10131 |  0.000306 |          2.49 |         39 |         1116 |            5155 |       0.633 |            0.39  |          0.133 |
| cumulative |    1990 |  2015 |    6170 |        8611 |   10802 |  0.000291 |          2.51 |         40 |         1166 |            5483 |       0.637 |            0.393 |          0.129 |
| cumulative |    1990 |  2016 |    6541 |        9121 |   11552 |  0.000278 |          2.53 |         39 |         1216 |            5856 |       0.642 |            0.395 |          0.125 |
| cumulative |    1990 |  2017 |    6928 |        9641 |   12408 |  0.000267 |          2.57 |         40 |         1269 |            6226 |       0.646 |            0.403 |          0.117 |
| cumulative |    1990 |  2018 |    7346 |       10178 |   13268 |  0.000256 |          2.61 |         40 |         1305 |            6663 |       0.655 |            0.407 |          0.111 |
| cumulative |    1990 |  2019 |    7736 |       10693 |   14183 |  0.000248 |          2.65 |         40 |         1336 |            7106 |       0.665 |            0.414 |          0.109 |
| cumulative |    1990 |  2020 |    8106 |       11237 |   15037 |  0.000238 |          2.68 |         39 |         1392 |            7474 |       0.665 |            0.422 |          0.106 |
| cumulative |    1990 |  2021 |    8520 |       11787 |   16017 |  0.000231 |          2.72 |         38 |         1417 |            7961 |       0.675 |            0.429 |          0.1   |
| cumulative |    1990 |  2022 |    8896 |       12302 |   17000 |  0.000225 |          2.76 |         38 |         1448 |            8360 |       0.68  |            0.437 |          0.098 |
| cumulative |    1990 |  2023 |    9261 |       12840 |   17958 |  0.000218 |          2.8  |         38 |         1489 |            8788 |       0.684 |            0.446 |          0.096 |
| cumulative |    1990 |  2024 |    9659 |       13388 |   18881 |  0.000211 |          2.82 |         38 |         1522 |            9223 |       0.689 |            0.451 |          0.092 |
| cumulative |    1990 |  2025 |   10047 |       13897 |   19774 |  0.000205 |          2.85 |         38 |         1548 |            9647 |       0.694 |            0.455 |          0.09  |
| cumulative |    1990 |  2026 |   10311 |       14225 |   20407 |  0.000202 |          2.87 |         38 |         1548 |            9985 |       0.702 |            0.458 |          0.088 |
| window     |    1990 |  1994 |     288 |         498 |     362 |  0.00293  |          1.45 |          7 |          188 |              16 |       0.032 |            0.209 |          0.524 |
| window     |    1995 |  1999 |     912 |        1458 |    1247 |  0.00117  |          1.71 |         29 |          425 |             187 |       0.128 |            0.247 |          0.315 |
| window     |    2000 |  2004 |    1406 |        2357 |    2461 |  0.000886 |          2.09 |          7 |          530 |             658 |       0.279 |            0.387 |          0.295 |
| window     |    2005 |  2009 |    1730 |        2883 |    2986 |  0.000719 |          2.07 |          2 |          642 |             713 |       0.247 |            0.371 |          0.26  |
| window     |    2010 |  2014 |    1492 |        2867 |    3184 |  0.000775 |          2.22 |          1 |          685 |             654 |       0.228 |            0.49  |          0.334 |
| window     |    2015 |  2019 |    1908 |        3452 |    4126 |  0.000693 |          2.39 |          2 |          734 |            1138 |       0.33  |            0.476 |          0.236 |
| window     |    2020 |  2024 |    1923 |        3638 |    4851 |  0.000733 |          2.67 |          0 |          679 |            1598 |       0.439 |            0.579 |          0.222 |
| window     |    2025 |  2026 |     652 |        1393 |    1592 |  0.00164  |          2.29 |          0 |          343 |             262 |       0.188 |            0.561 |          0.443 |
