# Company network

Two companies are linked when they appear in the same EC merger case.

## Case-company (bipartite) graph
- Case nodes: 10,169
- Company nodes: 14,067
- Participation edges: 24,837
- Connected components: 1,659
- Largest component: 17,592 nodes (72.6% of case and company nodes)

## Company co-participation network (projection)
- Companies (nodes): 14,067
- Links (distinct company pairs): 19,752
- Links shared in 2+ cases: 799 (max 22 cases)
- Density: 2.00e-04
- Mean degree: 2.81 (median 2, max 180)
- Isolated companies (only in single-company cases): 117
- Connected components: 1,659
- Largest component: 9,673 companies (68.8%)
- Second largest component: 19 companies
- Average clustering coefficient: 0.449
- Transitivity (global clustering): 0.105
- Degree assortativity: -0.028
- Diameter of largest component (approximate lower bound): 22

## Communities (Louvain, weighted, largest component)
- Communities: 68
- Modularity: 0.848
- Seed: 42

|   community |   companies | largest members (by degree)                                                   |
|------------:|------------:|:------------------------------------------------------------------------------|
|           0 |         404 | CARLYLE, PERMIRA, WARBURG PINCUS, ADVENT, TA ASSOCIATES                       |
|           1 |         344 | CDC, ENGIE, AXA, PREDICA, GENERALI                                            |
|           2 |         284 | BLACKSTONE, CDPQ, VISTA, CPP INVESTMENTS, AUSTRALIANSUPER                     |
|           3 |         279 | CINVEN, CPPIB, OTPP, GIP, ONEX                                                |
|           4 |         278 | TPG, APOLLO, BRIDGEPOINT, OAKTREE, APAX                                       |
|           5 |         277 | GOLDMAN SACHS, DEUTSCHE BANK, BARCLAYS, CERBERUS, LONE STAR                   |
|           6 |         252 | ALLIANZ, BCI, OMERS, ABP, AIMCO                                               |
|           7 |         239 | MUBADALA, SWISS LIFE, DIGITALBRIDGE, BLACKROCK, SILVER LAKE                   |
|           8 |         239 | BAIN CAPITAL, PAI PARTNERS, ADVENT INTERNATIONAL, PAI, BAIN CAPITAL INVESTORS |
|           9 |         229 | MACQUARIE, GE, PGGM, MOL, ABERDEEN                                            |

## Top 15 companies by degree
| company       |   n_cases |   degree |   weighted_degree |   betweenness |
|:--------------|----------:|---------:|------------------:|--------------:|
| GOLDMAN SACHS |       108 |      180 |               213 |        0.1471 |
| BLACKSTONE    |        92 |      151 |               168 |        0.0969 |
| CARLYLE       |        96 |      140 |               154 |        0.0862 |
| MACQUARIE     |        71 |      132 |               160 |        0.0857 |
| SIEMENS       |        67 |       96 |               100 |        0.0639 |
| ALLIANZ       |        57 |       95 |               107 |        0.0493 |
| MITSUI        |        49 |       91 |                96 |        0.0437 |
| CINVEN        |        69 |       90 |               102 |        0.0380 |
| CPPIB         |        45 |       88 |               101 |        0.0489 |
| MITSUBISHI    |        50 |       84 |                96 |        0.0371 |
| CDC           |        38 |       81 |                95 |        0.0395 |
| OTPP          |        44 |       81 |                98 |        0.0503 |
| EDF           |        49 |       80 |                92 |        0.0377 |
| TPG           |        44 |       80 |                87 |        0.0244 |
| 3I            |        47 |       78 |                82 |        0.0504 |

## Top 15 companies by betweenness (approximate, 1000 sampled sources, largest component)
| company        |   n_cases |   degree |   weighted_degree |   betweenness |
|:---------------|----------:|---------:|------------------:|--------------:|
| GOLDMAN SACHS  |       108 |      180 |               213 |        0.1471 |
| BLACKSTONE     |        92 |      151 |               168 |        0.0969 |
| CARLYLE        |        96 |      140 |               154 |        0.0862 |
| MACQUARIE      |        71 |      132 |               160 |        0.0857 |
| SIEMENS        |        67 |       96 |               100 |        0.0639 |
| 3I             |        47 |       78 |                82 |        0.0504 |
| OTPP           |        44 |       81 |                98 |        0.0503 |
| ALLIANZ        |        57 |       95 |               107 |        0.0493 |
| CPPIB          |        45 |       88 |               101 |        0.0489 |
| PERMIRA        |        42 |       77 |                80 |        0.0486 |
| MITSUI         |        49 |       91 |                96 |        0.0437 |
| BROOKFIELD     |        46 |       76 |                86 |        0.0422 |
| CDC            |        38 |       81 |                95 |        0.0395 |
| WARBURG PINCUS |        34 |       62 |                68 |        0.0389 |
| CINVEN         |        69 |       90 |               102 |        0.0380 |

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
| cumulative |    1990 |  1995 |     398 |         665 |     488 |  0.00221  |          1.47 |         14 |          245 |              22 |       0.033 |            0.2   |          0.454 |            7 | MANNESMANN    |             5 |        0.561 |                     0.318 |
| cumulative |    1990 |  1996 |     529 |         851 |     643 |  0.00178  |          1.51 |         23 |          296 |              57 |       0.067 |            0.197 |          0.393 |            8 | PHILIPS       |             7 |        0.738 |                     0.193 |
| cumulative |    1990 |  1997 |     697 |        1106 |     899 |  0.00147  |          1.63 |         29 |          351 |              93 |       0.084 |            0.226 |          0.347 |           13 | BT            |            10 |        0.775 |                     0.14  |
| cumulative |    1990 |  1998 |     919 |        1408 |    1205 |  0.00122  |          1.71 |         35 |          403 |             146 |       0.104 |            0.238 |          0.308 |           14 | BT            |            13 |        0.819 |                     0.123 |
| cumulative |    1990 |  1999 |    1198 |        1783 |    1569 |  0.000988 |          1.76 |         42 |          474 |             361 |       0.202 |            0.235 |          0.26  |           19 | BT            |            18 |        0.877 |                     0.097 |
| cumulative |    1990 |  2000 |    1528 |        2251 |    2177 |  0.00086  |          1.93 |         45 |          524 |             652 |       0.29  |            0.274 |          0.257 |           31 | DEUTSCHE BANK |            28 |        0.891 |                     0.074 |
| cumulative |    1990 |  2001 |    1863 |        2699 |    2711 |  0.000745 |          2.01 |         50 |          572 |             968 |       0.359 |            0.29  |          0.237 |           36 | SIEMENS       |            28 |        0.904 |                     0.069 |
| cumulative |    1990 |  2002 |    2141 |        3097 |    3174 |  0.000662 |          2.05 |         53 |          636 |            1211 |       0.391 |            0.302 |          0.23  |           43 | SIEMENS       |            34 |        0.908 |                     0.059 |
| cumulative |    1990 |  2003 |    2353 |        3390 |    3530 |  0.000615 |          2.08 |         55 |          672 |            1424 |       0.42  |            0.309 |          0.222 |           47 | SIEMENS       |            35 |        0.91  |                     0.06  |
| cumulative |    1990 |  2004 |    2598 |        3706 |    3946 |  0.000575 |          2.13 |         56 |          690 |            1684 |       0.454 |            0.319 |          0.211 |           52 | SIEMENS       |            44 |        0.911 |                     0.049 |
| cumulative |    1990 |  2005 |    2917 |        4109 |    4454 |  0.000528 |          2.17 |         62 |          729 |            1996 |       0.486 |            0.318 |          0.194 |           56 | SIEMENS       |            43 |        0.91  |                     0.046 |
| cumulative |    1990 |  2006 |    3271 |        4570 |    5059 |  0.000485 |          2.21 |         66 |          774 |            2432 |       0.532 |            0.325 |          0.179 |           60 | SIEMENS       |            44 |        0.91  |                     0.049 |
| cumulative |    1990 |  2007 |    3673 |        5076 |    5680 |  0.000441 |          2.24 |         71 |          839 |            2791 |       0.55  |            0.324 |          0.164 |           63 | SIEMENS       |            49 |        0.904 |                     0.048 |
| cumulative |    1990 |  2008 |    4023 |        5538 |    6285 |  0.00041  |          2.27 |         75 |          885 |            3120 |       0.563 |            0.329 |          0.159 |           72 | GOLDMAN SACHS |            49 |        0.903 |                     0.048 |
| cumulative |    1990 |  2009 |    4282 |        5908 |    6788 |  0.000389 |          2.3  |         75 |          937 |            3353 |       0.568 |            0.339 |          0.16  |           73 | GOLDMAN SACHS |            50 |        0.9   |                     0.043 |
| cumulative |    1990 |  2010 |    4555 |        6288 |    7287 |  0.000369 |          2.32 |         74 |          979 |            3646 |       0.58  |            0.346 |          0.16  |           75 | GOLDMAN SACHS |            51 |        0.901 |                     0.045 |
| cumulative |    1990 |  2011 |    4870 |        6759 |    7980 |  0.000349 |          2.36 |         75 |         1034 |            3959 |       0.586 |            0.358 |          0.163 |           77 | GOLDMAN SACHS |            52 |        0.901 |                     0.044 |
| cumulative |    1990 |  2012 |    5151 |        7182 |    8553 |  0.000332 |          2.38 |         77 |         1097 |            4259 |       0.593 |            0.367 |          0.16  |           85 | GOLDMAN SACHS |            54 |        0.9   |                     0.065 |
| cumulative |    1990 |  2013 |    5428 |        7589 |    9126 |  0.000317 |          2.41 |         80 |         1135 |            4609 |       0.607 |            0.375 |          0.152 |          105 | GOLDMAN SACHS |            57 |        0.899 |                     0.065 |
| cumulative |    1990 |  2014 |    5728 |        8024 |    9783 |  0.000304 |          2.44 |         82 |         1169 |            4973 |       0.62  |            0.384 |          0.151 |          108 | GOLDMAN SACHS |            61 |        0.9   |                     0.048 |
| cumulative |    1990 |  2015 |    6068 |        8498 |   10441 |  0.000289 |          2.46 |         85 |         1224 |            5297 |       0.623 |            0.386 |          0.147 |          117 | GOLDMAN SACHS |            59 |        0.897 |                     0.062 |
| cumulative |    1990 |  2016 |    6455 |        9017 |   11187 |  0.000275 |          2.48 |         88 |         1281 |            5668 |       0.629 |            0.39  |          0.141 |          122 | GOLDMAN SACHS |            63 |        0.893 |                     0.054 |
| cumulative |    1990 |  2017 |    6855 |        9547 |   12061 |  0.000265 |          2.53 |         92 |         1336 |            6031 |       0.632 |            0.396 |          0.136 |          129 | GOLDMAN SACHS |            63 |        0.885 |                     0.039 |
| cumulative |    1990 |  2018 |    7265 |       10093 |   12914 |  0.000254 |          2.56 |         95 |         1386 |            6471 |       0.641 |            0.4   |          0.13  |          139 | GOLDMAN SACHS |            61 |        0.88  |                     0.046 |
| cumulative |    1990 |  2019 |    7684 |       10652 |   13867 |  0.000244 |          2.6  |         94 |         1424 |            6937 |       0.651 |            0.407 |          0.127 |          140 | GOLDMAN SACHS |            60 |        0.875 |                     0.042 |
| cumulative |    1990 |  2020 |    8035 |       11186 |   14682 |  0.000235 |          2.63 |         99 |         1485 |            7282 |       0.651 |            0.416 |          0.124 |          147 | GOLDMAN SACHS |            62 |        0.873 |                     0.048 |
| cumulative |    1990 |  2021 |    8468 |       11755 |   15706 |  0.000227 |          2.67 |        105 |         1518 |            7777 |       0.662 |            0.423 |          0.118 |          167 | GOLDMAN SACHS |            59 |        0.865 |                     0.053 |
| cumulative |    1990 |  2022 |    8824 |       12247 |   16594 |  0.000221 |          2.71 |        110 |         1559 |            8137 |       0.664 |            0.431 |          0.115 |          171 | GOLDMAN SACHS |            57 |        0.861 |                     0.047 |
| cumulative |    1990 |  2023 |    9201 |       12799 |   17561 |  0.000214 |          2.74 |        110 |         1605 |            8553 |       0.668 |            0.438 |          0.113 |          177 | GOLDMAN SACHS |            64 |        0.856 |                     0.044 |
| cumulative |    1990 |  2024 |    9593 |       13325 |   18418 |  0.000207 |          2.76 |        116 |         1635 |            8974 |       0.673 |            0.443 |          0.11  |          178 | GOLDMAN SACHS |            63 |        0.853 |                     0.041 |
| cumulative |    1990 |  2025 |    9979 |       13828 |   19281 |  0.000202 |          2.79 |        118 |         1659 |            9429 |       0.682 |            0.446 |          0.107 |          180 | GOLDMAN SACHS |            69 |        0.85  |                     0.037 |
| cumulative |    1990 |  2026 |   10169 |       14067 |   19752 |  0.0002   |          2.81 |        117 |         1659 |            9673 |       0.688 |            0.449 |          0.105 |          180 | GOLDMAN SACHS |            68 |        0.848 |                     0.042 |
| window     |    1990 |  1994 |     288 |         497 |     361 |  0.00293  |          1.45 |          8 |          188 |              16 |       0.032 |            0.21  |          0.524 |            7 | MANNESMANN    |             4 |        0.463 |                     0.312 |
| window     |    1995 |  1999 |     910 |        1453 |    1220 |  0.00116  |          1.68 |         34 |          434 |             181 |       0.125 |            0.241 |          0.313 |           18 | BT            |            12 |        0.84  |                     0.122 |
| window     |    2000 |  2004 |    1400 |        2351 |    2403 |  0.00087  |          2.04 |         25 |          555 |             611 |       0.26  |            0.382 |          0.319 |           38 | SIEMENS       |            26 |        0.89  |                     0.069 |
| window     |    2005 |  2009 |    1684 |        2816 |    2866 |  0.000723 |          2.04 |         22 |          660 |             603 |       0.214 |            0.366 |          0.289 |           46 | GOLDMAN SACHS |            21 |        0.883 |                     0.095 |
| window     |    2010 |  2014 |    1446 |        2798 |    3031 |  0.000775 |          2.17 |         18 |          715 |             311 |       0.111 |            0.483 |          0.373 |           40 | MITSUBISHI    |            17 |        0.83  |                     0.177 |
| window     |    2015 |  2019 |    1956 |        3535 |    4152 |  0.000665 |          2.35 |         27 |          788 |            1097 |       0.31  |            0.467 |          0.264 |           56 | CPPIB         |            28 |        0.861 |                     0.08  |
| window     |    2020 |  2024 |    1909 |        3625 |    4684 |  0.000713 |          2.58 |         27 |          728 |            1463 |       0.404 |            0.562 |          0.258 |           60 | MACQUARIE     |            32 |        0.843 |                     0.072 |
| window     |    2025 |  2026 |     576 |        1248 |    1393 |  0.00179  |          2.23 |          6 |          328 |              86 |       0.069 |            0.562 |          0.481 |           21 | BROOKFIELD    |             6 |        0.762 |                     0.198 |

## Biggest hubs of each five-year window (degree inside the window)
|   rank | 1990-1994   | 1995-1999     | 2000-2004     | 2005-2009     | 2010-2014     | 2015-2019   | 2020-2024     | 2025-2026     |
|-------:|:------------|:--------------|:--------------|:--------------|:--------------|:------------|:--------------|:--------------|
|      1 | MANNESMANN  | BT            | SIEMENS       | GOLDMAN SACHS | MITSUBISHI    | CPPIB       | MACQUARIE     | BROOKFIELD    |
|      2 | PHILIPS     | SIEMENS       | GOLDMAN SACHS | DEUTSCHE BANK | GOLDMAN SACHS | ENGIE       | BLACKSTONE    | BCI           |
|      3 | ELF         | BERTELSMANN   | 3I            | 3I            | CARLYLE       | MACQUARIE   | OTPP          | BLACKSTONE    |
|      4 | THOMSON     | DEUTSCHE BANK | DEUTSCHE BANK | GE            | GDF SUEZ      | CARLYLE     | TA ASSOCIATES | TPG           |
|      5 | VIAG        | HOECHST       | APAX          | BLACKSTONE    | ALLIANZ       | ALLIANZ     | GOLDMAN SACHS | DIGITALBRIDGE |

## Community stability between cumulative snapshots five years apart
NMI of the Louvain partitions on the companies present in both giant components (1 = identical).

|   from |   to |   shared_companies |   nmi |
|-------:|-----:|-------------------:|------:|
|   2000 | 2005 |                652 | 0.871 |
|   2005 | 2010 |              1,996 | 0.771 |
|   2010 | 2015 |              3,646 | 0.795 |
|   2015 | 2020 |              5,297 | 0.773 |
|   2020 | 2025 |              7,282 | 0.758 |
