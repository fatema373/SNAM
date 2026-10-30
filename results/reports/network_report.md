# Company network

Two companies are linked when they appear in the same EC merger case.

## Case-company (bipartite) graph
- Case nodes: 10,169
- Company nodes: 14,878
- Participation edges: 25,944
- Connected components: 1,579
- Largest component: 18,680 nodes (74.6% of case and company nodes)

## Company co-participation network (projection)
- Companies (nodes): 14,878
- Links (distinct company pairs): 22,835
- Links shared in 2+ cases: 849 (max 22 cases)
- Density: 2.06e-04
- Mean degree: 3.07 (median 2, max 201)
- Isolated companies (only in single-company cases): 117
- Connected components: 1,579
- Largest component: 10,595 companies (71.2%)
- Second largest component: 19 companies
- Average clustering coefficient: 0.514
- Transitivity (global clustering): 0.125
- Degree assortativity: -0.028
- Diameter of largest component (approximate lower bound): 21

## Communities (Louvain, weighted, largest component)
- Communities: 68
- Modularity: 0.851
- Seed: 42

|   community |   companies | largest members (by degree)                                                        |
|------------:|------------:|:-----------------------------------------------------------------------------------|
|           0 |         420 | CDC, EDF, AXA, GENERALI, TOTAL                                                     |
|           1 |         405 | MACQUARIE, ALLIANZ, CPPIB, OTPP, BCI                                               |
|           2 |         346 | CARLYLE, TA ASSOCIATES, CD & R, VITOL, FRANCISCO PARTNERS                          |
|           3 |         341 | GOLDMAN SACHS, TPG, APAX, BARCLAYS, CERBERUS                                       |
|           4 |         281 | PERMIRA, ADVENT, EURAZEO, EFMS, HG                                                 |
|           5 |         267 | BAIN CAPITAL, ADVENT INTERNATIONAL, BC PARTNERS, APOLLO MANAGEMENT, PARTNERS GROUP |
|           6 |         263 | SIEMENS, PHILIPS, ERICSSON, THOMSON, ALCATEL                                       |
|           7 |         263 | BP, SHELL, BASF, AVNET, SONATRACH                                                  |
|           8 |         249 | INEOS, THYSSENKRUPP, EADS, FINMECCANICA, THALES                                    |
|           9 |         249 | ENI, MORGAN STANLEY, ENEL, HOCHTIEF, DEUTSCHE TELEKOM                              |

## Top 15 companies by degree
| company       |   n_cases |   degree |   weighted_degree |   betweenness |
|:--------------|----------:|---------:|------------------:|--------------:|
| GOLDMAN SACHS |       108 |      201 |               238 |        0.1240 |
| CARLYLE       |        98 |      158 |               173 |        0.0915 |
| BLACKSTONE    |        93 |      156 |               174 |        0.0934 |
| MACQUARIE     |        71 |      143 |               171 |        0.0741 |
| ALLIANZ       |        58 |      107 |               120 |        0.0467 |
| SIEMENS       |        68 |      102 |               107 |        0.0570 |
| CINVEN        |        69 |      100 |               112 |        0.0434 |
| MITSUI        |        49 |       97 |               103 |        0.0363 |
| CPPIB         |        46 |       93 |               107 |        0.0424 |
| MITSUBISHI    |        51 |       92 |               107 |        0.0389 |
| TPG           |        45 |       90 |               101 |        0.0327 |
| BAIN CAPITAL  |        55 |       87 |                93 |        0.0331 |
| CDC           |        38 |       86 |               101 |        0.0344 |
| PERMIRA       |        43 |       86 |                89 |        0.0490 |
| EDF           |        49 |       83 |                95 |        0.0431 |

## Top 15 companies by betweenness (approximate, 1000 sampled sources, largest component)
| company       |   n_cases |   degree |   weighted_degree |   betweenness |
|:--------------|----------:|---------:|------------------:|--------------:|
| GOLDMAN SACHS |       108 |      201 |               238 |        0.1240 |
| BLACKSTONE    |        93 |      156 |               174 |        0.0934 |
| CARLYLE       |        98 |      158 |               173 |        0.0915 |
| MACQUARIE     |        71 |      143 |               171 |        0.0741 |
| SIEMENS       |        68 |      102 |               107 |        0.0570 |
| PERMIRA       |        43 |       86 |                89 |        0.0490 |
| ALLIANZ       |        58 |      107 |               120 |        0.0467 |
| 3I            |        47 |       82 |                86 |        0.0449 |
| OTPP          |        44 |       83 |               101 |        0.0445 |
| CINVEN        |        69 |      100 |               112 |        0.0434 |
| EDF           |        49 |       83 |                95 |        0.0431 |
| CPPIB         |        46 |       93 |               107 |        0.0424 |
| DEUTSCHE BANK |        42 |       78 |                85 |        0.0414 |
| BROOKFIELD    |        46 |       77 |                87 |        0.0398 |
| MITSUBISHI    |        51 |       92 |               107 |        0.0389 |

## Snapshots
Cumulative: all cases from 1990 up to the end year. Window: cases inside the five-year window only.
2026 is a partial year.

| kind       |   start |   end |   cases |   companies |   links |   density |   mean_degree |   isolated |   components |   lcc_companies |   lcc_share |   avg_clustering |   transitivity |   max_degree | top_hub       |   communities |   modularity |   largest_community_share |
|:-----------|--------:|------:|--------:|------------:|--------:|----------:|--------------:|-----------:|-------------:|----------------:|------------:|-----------------:|---------------:|-------------:|:--------------|--------------:|-------------:|--------------------------:|
| cumulative |    1990 |  1990 |      11 |          22 |      11 |  0.0476   |          1    |          0 |           11 |               2 |       0.091 |            0     |          0     |            1 | AG            |             1 |        0     |                     1     |
| cumulative |    1990 |  1991 |      75 |         141 |      88 |  0.00892  |          1.25 |          3 |           62 |               6 |       0.043 |            0.14  |          0.6   |            5 | ELF           |             2 |        0.111 |                     0.667 |
| cumulative |    1990 |  1992 |     134 |         245 |     159 |  0.00532  |          1.3  |          4 |          102 |               8 |       0.033 |            0.155 |          0.515 |            5 | ELF           |             2 |        0.305 |                     0.625 |
| cumulative |    1990 |  1993 |     193 |         352 |     248 |  0.00401  |          1.41 |          4 |          138 |              11 |       0.031 |            0.203 |          0.533 |            7 | MANNESMANN    |             3 |        0.368 |                     0.455 |
| cumulative |    1990 |  1994 |     288 |         497 |     361 |  0.00293  |          1.45 |          8 |          188 |              16 |       0.032 |            0.21  |          0.524 |            7 | MANNESMANN    |             4 |        0.463 |                     0.312 |
| cumulative |    1990 |  1995 |     398 |         666 |     489 |  0.00221  |          1.47 |         15 |          246 |              22 |       0.033 |            0.205 |          0.46  |            7 | MANNESMANN    |             5 |        0.561 |                     0.318 |
| cumulative |    1990 |  1996 |     529 |         855 |     656 |  0.0018   |          1.53 |         23 |          295 |              57 |       0.067 |            0.213 |          0.411 |            8 | PHILIPS       |             7 |        0.738 |                     0.193 |
| cumulative |    1990 |  1997 |     697 |        1142 |    1030 |  0.00158  |          1.8  |         27 |          339 |              97 |       0.085 |            0.295 |          0.449 |           13 | BT            |            11 |        0.781 |                     0.134 |
| cumulative |    1990 |  1998 |     919 |        1458 |    1388 |  0.00131  |          1.9  |         33 |          386 |             153 |       0.105 |            0.31  |          0.392 |           19 | DEUTSCHE BANK |            11 |        0.803 |                     0.163 |
| cumulative |    1990 |  1999 |    1198 |        1841 |    1783 |  0.00105  |          1.94 |         42 |          454 |             382 |       0.207 |            0.305 |          0.336 |           21 | DEUTSCHE BANK |            18 |        0.878 |                     0.107 |
| cumulative |    1990 |  2000 |    1528 |        2319 |    2431 |  0.000904 |          2.1  |         44 |          501 |             746 |       0.322 |            0.335 |          0.305 |           37 | DEUTSCHE BANK |            28 |        0.897 |                     0.068 |
| cumulative |    1990 |  2001 |    1863 |        2778 |    3002 |  0.000778 |          2.16 |         50 |          548 |            1092 |       0.393 |            0.345 |          0.278 |           39 | DEUTSCHE BANK |            33 |        0.908 |                     0.062 |
| cumulative |    1990 |  2002 |    2141 |        3211 |    3591 |  0.000697 |          2.24 |         50 |          604 |            1451 |       0.452 |            0.365 |          0.276 |           44 | SIEMENS       |            37 |        0.919 |                     0.062 |
| cumulative |    1990 |  2003 |    2353 |        3530 |    4051 |  0.00065  |          2.3  |         52 |          640 |            1670 |       0.473 |            0.377 |          0.276 |           52 | SIEMENS       |            45 |        0.919 |                     0.048 |
| cumulative |    1990 |  2004 |    2598 |        3861 |    4509 |  0.000605 |          2.34 |         53 |          659 |            1910 |       0.495 |            0.386 |          0.26  |           57 | SIEMENS       |            45 |        0.916 |                     0.052 |
| cumulative |    1990 |  2005 |    2917 |        4309 |    5184 |  0.000559 |          2.41 |         59 |          692 |            2286 |       0.531 |            0.392 |          0.247 |           61 | SIEMENS       |            46 |        0.915 |                     0.054 |
| cumulative |    1990 |  2006 |    3271 |        4873 |    6163 |  0.000519 |          2.53 |         63 |          730 |            2796 |       0.574 |            0.419 |          0.247 |           65 | SIEMENS       |            50 |        0.914 |                     0.045 |
| cumulative |    1990 |  2007 |    3673 |        5483 |    7185 |  0.000478 |          2.62 |         67 |          774 |            3311 |       0.604 |            0.437 |          0.232 |           72 | GOLDMAN SACHS |            47 |        0.907 |                     0.053 |
| cumulative |    1990 |  2008 |    4023 |        6032 |    8078 |  0.000444 |          2.68 |         71 |          813 |            3771 |       0.625 |            0.451 |          0.227 |           85 | GOLDMAN SACHS |            52 |        0.908 |                     0.046 |
| cumulative |    1990 |  2009 |    4282 |        6469 |    8784 |  0.00042  |          2.72 |         71 |          862 |            4095 |       0.633 |            0.466 |          0.227 |           87 | GOLDMAN SACHS |            54 |        0.907 |                     0.045 |
| cumulative |    1990 |  2010 |    4555 |        6905 |    9517 |  0.000399 |          2.76 |         70 |          898 |            4421 |       0.64  |            0.474 |          0.231 |           89 | GOLDMAN SACHS |            54 |        0.906 |                     0.038 |
| cumulative |    1990 |  2011 |    4870 |        7426 |   10410 |  0.000378 |          2.8  |         71 |          956 |            4762 |       0.641 |            0.481 |          0.232 |           91 | GOLDMAN SACHS |            58 |        0.905 |                     0.046 |
| cumulative |    1990 |  2012 |    5151 |        7897 |   11177 |  0.000358 |          2.83 |         73 |         1010 |            5135 |       0.65  |            0.489 |          0.227 |          100 | GOLDMAN SACHS |            58 |        0.903 |                     0.04  |
| cumulative |    1990 |  2013 |    5428 |        8329 |   11843 |  0.000341 |          2.84 |         76 |         1045 |            5489 |       0.659 |            0.495 |          0.211 |          126 | GOLDMAN SACHS |            58 |        0.903 |                     0.041 |
| cumulative |    1990 |  2014 |    5728 |        8809 |   12660 |  0.000326 |          2.87 |         79 |         1080 |            5867 |       0.666 |            0.502 |          0.207 |          129 | GOLDMAN SACHS |            61 |        0.902 |                     0.066 |
| cumulative |    1990 |  2015 |    6068 |        9321 |   13445 |  0.00031  |          2.88 |         83 |         1138 |            6210 |       0.666 |            0.502 |          0.2   |          138 | GOLDMAN SACHS |            59 |        0.898 |                     0.052 |
| cumulative |    1990 |  2016 |    6455 |        9855 |   14254 |  0.000294 |          2.89 |         86 |         1192 |            6605 |       0.67  |            0.5   |          0.19  |          143 | GOLDMAN SACHS |            66 |        0.894 |                     0.045 |
| cumulative |    1990 |  2017 |    6855 |       10384 |   15152 |  0.000281 |          2.92 |         89 |         1243 |            7015 |       0.676 |            0.499 |          0.179 |          150 | GOLDMAN SACHS |            66 |        0.888 |                     0.054 |
| cumulative |    1990 |  2018 |    7265 |       10925 |   16002 |  0.000268 |          2.93 |         95 |         1298 |            7441 |       0.681 |            0.497 |          0.168 |          160 | GOLDMAN SACHS |            61 |        0.884 |                     0.054 |
| cumulative |    1990 |  2019 |    7684 |       11482 |   16954 |  0.000257 |          2.95 |         93 |         1339 |            7893 |       0.687 |            0.498 |          0.162 |          161 | GOLDMAN SACHS |            65 |        0.879 |                     0.037 |
| cumulative |    1990 |  2020 |    8035 |       12010 |   17767 |  0.000246 |          2.96 |         98 |         1398 |            8251 |       0.687 |            0.502 |          0.156 |          168 | GOLDMAN SACHS |            62 |        0.876 |                     0.046 |
| cumulative |    1990 |  2021 |    8468 |       12579 |   18791 |  0.000238 |          2.99 |        104 |         1436 |            8707 |       0.692 |            0.505 |          0.146 |          188 | GOLDMAN SACHS |            63 |        0.869 |                     0.049 |
| cumulative |    1990 |  2022 |    8824 |       13070 |   19677 |  0.00023  |          3.01 |        110 |         1478 |            9071 |       0.694 |            0.508 |          0.141 |          192 | GOLDMAN SACHS |            59 |        0.865 |                     0.046 |
| cumulative |    1990 |  2023 |    9201 |       13615 |   20643 |  0.000223 |          3.03 |        110 |         1523 |            9479 |       0.696 |            0.512 |          0.136 |          198 | GOLDMAN SACHS |            63 |        0.859 |                     0.038 |
| cumulative |    1990 |  2024 |    9593 |       14137 |   21500 |  0.000215 |          3.04 |        116 |         1551 |            9912 |       0.701 |            0.513 |          0.132 |          199 | GOLDMAN SACHS |            71 |        0.857 |                     0.052 |
| cumulative |    1990 |  2025 |    9979 |       14640 |   22363 |  0.000209 |          3.06 |        118 |         1576 |           10368 |       0.708 |            0.513 |          0.127 |          201 | GOLDMAN SACHS |            70 |        0.855 |                     0.036 |
| cumulative |    1990 |  2026 |   10169 |       14878 |   22835 |  0.000206 |          3.07 |        117 |         1579 |           10595 |       0.712 |            0.514 |          0.125 |          201 | GOLDMAN SACHS |            68 |        0.851 |                     0.04  |
| window     |    1990 |  1994 |     288 |         497 |     361 |  0.00293  |          1.45 |          8 |          188 |              16 |       0.032 |            0.21  |          0.524 |            7 | MANNESMANN    |             4 |        0.463 |                     0.312 |
| window     |    1995 |  1999 |     910 |        1513 |    1435 |  0.00125  |          1.9  |         34 |          415 |             194 |       0.128 |            0.329 |          0.413 |           19 | BT            |            11 |        0.839 |                     0.144 |
| window     |    2000 |  2004 |    1400 |        2458 |    2754 |  0.000912 |          2.24 |         21 |          537 |             723 |       0.294 |            0.445 |          0.37  |           43 | SIEMENS       |            27 |        0.902 |                     0.069 |
| window     |    2005 |  2009 |    1684 |        3255 |    4303 |  0.000813 |          2.64 |         21 |          602 |            1036 |       0.318 |            0.557 |          0.402 |           60 | GOLDMAN SACHS |            32 |        0.912 |                     0.083 |
| window     |    2010 |  2014 |    1446 |        3058 |    3923 |  0.000839 |          2.57 |         19 |          691 |             354 |       0.116 |            0.58  |          0.451 |           45 | CARLYLE       |            18 |        0.841 |                     0.124 |
| window     |    2015 |  2019 |    1956 |        3605 |    4370 |  0.000673 |          2.42 |         29 |          789 |            1131 |       0.314 |            0.488 |          0.276 |           57 | CPPIB         |            25 |        0.862 |                     0.088 |
| window     |    2020 |  2024 |    1909 |        3623 |    4681 |  0.000713 |          2.58 |         28 |          728 |            1462 |       0.404 |            0.562 |          0.258 |           60 | MACQUARIE     |            30 |        0.844 |                     0.078 |
| window     |    2025 |  2026 |     576 |        1249 |    1393 |  0.00179  |          2.23 |          6 |          329 |              86 |       0.069 |            0.562 |          0.482 |           21 | BROOKFIELD    |             6 |        0.762 |                     0.198 |

## Biggest hubs of each five-year window (degree inside the window)
|   rank | 1990-1994   | 1995-1999     | 2000-2004     | 2005-2009     | 2010-2014     | 2015-2019   | 2020-2024     | 2025-2026     |
|-------:|:------------|:--------------|:--------------|:--------------|:--------------|:------------|:--------------|:--------------|
|      1 | MANNESMANN  | BT            | SIEMENS       | GOLDMAN SACHS | CARLYLE       | CPPIB       | MACQUARIE     | BROOKFIELD    |
|      2 | PHILIPS     | DEUTSCHE BANK | GOLDMAN SACHS | DEUTSCHE BANK | GOLDMAN SACHS | ENGIE       | BLACKSTONE    | BCI           |
|      3 | ELF         | SIEMENS       | 3I            | 3I            | MITSUBISHI    | MACQUARIE   | OTPP          | BLACKSTONE    |
|      4 | THOMSON     | BERTELSMANN   | CINVEN        | CARLYLE       | AXA           | CARLYLE     | TA ASSOCIATES | TPG           |
|      5 | VIAG        | HOECHST       | DEUTSCHE BANK | GE            | GDF SUEZ      | ALLIANZ     | GOLDMAN SACHS | DIGITALBRIDGE |

## Community stability between cumulative snapshots five years apart
NMI of the Louvain partitions on the companies present in both giant components (1 = identical).

|   from |   to |   shared_companies |   nmi |
|-------:|-----:|-------------------:|------:|
|   2000 | 2005 |                746 | 0.845 |
|   2005 | 2010 |              2,286 | 0.789 |
|   2010 | 2015 |              4,421 | 0.806 |
|   2015 | 2020 |              6,210 | 0.764 |
|   2020 | 2025 |              8,251 | 0.758 |
