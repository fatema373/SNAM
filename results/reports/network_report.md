# Company network

Two companies are linked when they appear in the same EC merger case.

## Case-company (bipartite) graph
- Case nodes: 10,311
- Company nodes: 14,251
- Participation edges: 25,455
- Connected components: 1,551
- Largest component: 18,215 nodes (74.2% of case and company nodes)

## Company co-participation network (projection)
- Companies (nodes): 14,251
- Links (distinct company pairs): 20,423
- Links shared in 2+ cases: 840 (max 22 cases)
- Density: 2.01e-04
- Mean degree: 2.87 (median 2, max 202)
- Isolated companies (only in single-company cases): 38
- Connected components: 1,551
- Largest component: 10,014 companies (70.3%)
- Second largest component: 19 companies
- Average clustering coefficient: 0.457
- Transitivity (global clustering): 0.092
- Degree assortativity: -0.033
- Diameter of largest component (approximate lower bound): 22

## Communities (Louvain, weighted, largest component)
- Communities: 66
- Modularity: 0.841
- Seed: 42

|   community |   companies | largest members (by degree)                                       |
|------------:|------------:|:------------------------------------------------------------------|
|           0 |         372 | CDC, EDF, ENGIE, AXA, GENERALI                                    |
|           1 |         358 | GOLDMAN SACHS, TPG, CD & R, APAX, OAKTREE                         |
|           2 |         311 | BAIN CAPITAL, ADVENT, EURAZEO, ADVENT INTERNATIONAL, EFMS         |
|           3 |         307 | SHELL, BASF, VITOL, DUPONT, DOW                                   |
|           4 |         301 | CVC, CINVEN, PAI, CANDOVER, CHARTERHOUSE                          |
|           5 |         291 | KKR, TELEFONICA, TRITON, LIBERTY GLOBAL, ATP                      |
|           6 |         277 | ENI, EON, MORGAN STANLEY, ORANGE, ENEL                            |
|           7 |         272 | APG, GE, PGGM, ARDIAN, DIF                                        |
|           8 |         251 | PERMIRA, WARBURG PINCUS, PAI PARTNERS, SANTANDER, BANCO SANTANDER |
|           9 |         246 | MACQUARIE, SWISS LIFE, DIGITALBRIDGE, MOL, SILVER LAKE            |

## Top 15 companies by degree
| company       |   n_cases |   degree |   weighted_degree |   betweenness |
|:--------------|----------:|---------:|------------------:|--------------:|
| KKR           |       133 |      202 |               218 |        0.1225 |
| CVC           |       143 |      197 |               219 |        0.1002 |
| GOLDMAN SACHS |       108 |      181 |               215 |        0.1124 |
| BLACKSTONE    |        92 |      152 |               169 |        0.0861 |
| CARLYLE       |        97 |      143 |               160 |        0.0802 |
| MACQUARIE     |        72 |      135 |               163 |        0.0751 |
| SIEMENS       |        68 |      100 |               105 |        0.0593 |
| ALLIANZ       |        57 |       96 |               108 |        0.0551 |
| CINVEN        |        70 |       93 |               111 |        0.0306 |
| MITSUI        |        49 |       91 |                96 |        0.0343 |
| CPPIB         |        45 |       90 |               103 |        0.0501 |
| MITSUBISHI    |        50 |       85 |                97 |        0.0344 |
| OTPP          |        44 |       82 |               101 |        0.0417 |
| TPG           |        44 |       82 |                89 |        0.0296 |
| APOLLO        |        58 |       81 |                87 |        0.0299 |

## Top 15 companies by betweenness (approximate, 1000 sampled sources, largest component)
| company       |   n_cases |   degree |   weighted_degree |   betweenness |
|:--------------|----------:|---------:|------------------:|--------------:|
| KKR           |       133 |      202 |               218 |        0.1225 |
| GOLDMAN SACHS |       108 |      181 |               215 |        0.1124 |
| CVC           |       143 |      197 |               219 |        0.1002 |
| BLACKSTONE    |        92 |      152 |               169 |        0.0861 |
| CARLYLE       |        97 |      143 |               160 |        0.0802 |
| MACQUARIE     |        72 |      135 |               163 |        0.0751 |
| SIEMENS       |        68 |      100 |               105 |        0.0593 |
| ALLIANZ       |        57 |       96 |               108 |        0.0551 |
| CPPIB         |        45 |       90 |               103 |        0.0501 |
| 3I            |        48 |       80 |                84 |        0.0454 |
| OTPP          |        44 |       82 |               101 |        0.0417 |
| PERMIRA       |        41 |       78 |                81 |        0.0379 |
| EDF           |        49 |       80 |                92 |        0.0375 |
| SHELL         |        32 |       48 |                50 |        0.0346 |
| MITSUBISHI    |        50 |       85 |                97 |        0.0344 |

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
| cumulative |    1990 |  1999 |    1200 |        1791 |    1597 |  0.000996 |          1.78 |         36 |          467 |             367 |       0.205 |            0.24  |          0.265 |
| cumulative |    1990 |  2000 |    1529 |        2259 |    2209 |  0.000866 |          1.96 |         37 |          515 |             656 |       0.29  |            0.278 |          0.256 |
| cumulative |    1990 |  2001 |    1866 |        2710 |    2751 |  0.000749 |          2.03 |         39 |          560 |             983 |       0.363 |            0.294 |          0.234 |
| cumulative |    1990 |  2002 |    2143 |        3107 |    3222 |  0.000668 |          2.07 |         39 |          619 |            1251 |       0.403 |            0.306 |          0.223 |
| cumulative |    1990 |  2003 |    2355 |        3399 |    3585 |  0.000621 |          2.11 |         39 |          653 |            1465 |       0.431 |            0.312 |          0.213 |
| cumulative |    1990 |  2004 |    2606 |        3723 |    4031 |  0.000582 |          2.17 |         38 |          664 |            1771 |       0.476 |            0.324 |          0.201 |
| cumulative |    1990 |  2005 |    2937 |        4144 |    4573 |  0.000533 |          2.21 |         38 |          698 |            2133 |       0.515 |            0.322 |          0.18  |
| cumulative |    1990 |  2006 |    3306 |        4622 |    5212 |  0.000488 |          2.26 |         38 |          740 |            2564 |       0.555 |            0.331 |          0.165 |
| cumulative |    1990 |  2007 |    3711 |        5128 |    5851 |  0.000445 |          2.28 |         38 |          797 |            2939 |       0.573 |            0.329 |          0.15  |
| cumulative |    1990 |  2008 |    4070 |        5606 |    6473 |  0.000412 |          2.31 |         40 |          849 |            3304 |       0.589 |            0.333 |          0.147 |
| cumulative |    1990 |  2009 |    4336 |        5985 |    6992 |  0.00039  |          2.34 |         40 |          898 |            3556 |       0.594 |            0.344 |          0.147 |
| cumulative |    1990 |  2010 |    4616 |        6370 |    7521 |  0.000371 |          2.36 |         39 |          934 |            3830 |       0.601 |            0.352 |          0.145 |
| cumulative |    1990 |  2011 |    4935 |        6840 |    8229 |  0.000352 |          2.41 |         39 |          983 |            4158 |       0.608 |            0.363 |          0.146 |
| cumulative |    1990 |  2012 |    5230 |        7289 |    8840 |  0.000333 |          2.43 |         40 |         1047 |            4450 |       0.611 |            0.372 |          0.146 |
| cumulative |    1990 |  2013 |    5514 |        7707 |    9439 |  0.000318 |          2.45 |         40 |         1088 |            4793 |       0.622 |            0.382 |          0.138 |
| cumulative |    1990 |  2014 |    5828 |        8157 |   10133 |  0.000305 |          2.48 |         39 |         1122 |            5164 |       0.633 |            0.39  |          0.137 |
| cumulative |    1990 |  2015 |    6170 |        8631 |   10805 |  0.00029  |          2.5  |         40 |         1174 |            5491 |       0.636 |            0.392 |          0.133 |
| cumulative |    1990 |  2016 |    6541 |        9141 |   11555 |  0.000277 |          2.53 |         39 |         1224 |            5856 |       0.641 |            0.395 |          0.13  |
| cumulative |    1990 |  2017 |    6928 |        9662 |   12413 |  0.000266 |          2.57 |         40 |         1276 |            6229 |       0.645 |            0.403 |          0.122 |
| cumulative |    1990 |  2018 |    7346 |       10202 |   13273 |  0.000255 |          2.6  |         40 |         1312 |            6678 |       0.655 |            0.406 |          0.116 |
| cumulative |    1990 |  2019 |    7736 |       10718 |   14188 |  0.000247 |          2.65 |         40 |         1341 |            7128 |       0.665 |            0.413 |          0.115 |
| cumulative |    1990 |  2020 |    8106 |       11263 |   15042 |  0.000237 |          2.67 |         39 |         1397 |            7493 |       0.665 |            0.421 |          0.112 |
| cumulative |    1990 |  2021 |    8520 |       11813 |   16026 |  0.00023  |          2.71 |         38 |         1422 |            7980 |       0.676 |            0.428 |          0.105 |
| cumulative |    1990 |  2022 |    8896 |       12328 |   17011 |  0.000224 |          2.76 |         38 |         1453 |            8377 |       0.68  |            0.436 |          0.103 |
| cumulative |    1990 |  2023 |    9261 |       12866 |   17972 |  0.000217 |          2.79 |         38 |         1493 |            8806 |       0.684 |            0.444 |          0.101 |
| cumulative |    1990 |  2024 |    9659 |       13414 |   18895 |  0.00021  |          2.82 |         38 |         1526 |            9236 |       0.689 |            0.45  |          0.096 |
| cumulative |    1990 |  2025 |   10047 |       13923 |   19789 |  0.000204 |          2.84 |         38 |         1551 |            9676 |       0.695 |            0.454 |          0.094 |
| cumulative |    1990 |  2026 |   10311 |       14251 |   20423 |  0.000201 |          2.87 |         38 |         1551 |           10014 |       0.703 |            0.457 |          0.092 |
| window     |    1990 |  1994 |     288 |         498 |     362 |  0.00293  |          1.45 |          7 |          188 |              16 |       0.032 |            0.209 |          0.524 |
| window     |    1995 |  1999 |     912 |        1461 |    1247 |  0.00117  |          1.71 |         29 |          428 |             187 |       0.128 |            0.247 |          0.317 |
| window     |    2000 |  2004 |    1406 |        2363 |    2461 |  0.000882 |          2.08 |          7 |          533 |             654 |       0.277 |            0.387 |          0.298 |
| window     |    2005 |  2009 |    1730 |        2890 |    2986 |  0.000715 |          2.07 |          2 |          648 |             704 |       0.244 |            0.371 |          0.265 |
| window     |    2010 |  2014 |    1492 |        2877 |    3185 |  0.00077  |          2.21 |          1 |          693 |             635 |       0.221 |            0.489 |          0.344 |
| window     |    2015 |  2019 |    1908 |        3467 |    4128 |  0.000687 |          2.38 |          2 |          740 |            1105 |       0.319 |            0.475 |          0.248 |
| window     |    2020 |  2024 |    1923 |        3648 |    4852 |  0.000729 |          2.66 |          0 |          684 |            1584 |       0.434 |            0.578 |          0.229 |
| window     |    2025 |  2026 |     652 |        1394 |    1592 |  0.00164  |          2.28 |          0 |          344 |             259 |       0.186 |            0.561 |          0.444 |
