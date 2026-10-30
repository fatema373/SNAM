# Company network

Two companies are linked when they appear in the same EC merger case.

## Case-company (bipartite) graph
- Case nodes: 10,169
- Company nodes: 14,072
- Participation edges: 25,110
- Connected components: 1,533
- Largest component: 17,980 nodes (74.2% of case and company nodes)

## Company co-participation network (projection)
- Companies (nodes): 14,072
- Links (distinct company pairs): 20,146
- Links shared in 2+ cases: 826 (max 22 cases)
- Density: 2.03e-04
- Mean degree: 2.86 (median 2, max 202)
- Isolated companies (only in single-company cases): 37
- Connected components: 1,533
- Largest component: 9,891 companies (70.3%)
- Second largest component: 19 companies
- Average clustering coefficient: 0.458
- Transitivity (global clustering): 0.092
- Degree assortativity: -0.033
- Diameter of largest component (approximate lower bound): 22

## Communities (Louvain, weighted, largest component)
- Communities: 70
- Modularity: 0.841
- Seed: 42

|   community |   companies | largest members (by degree)                                             |
|------------:|------------:|:------------------------------------------------------------------------|
|           0 |         421 | CDC, EDF, ENGIE, AXA, PREDICA                                           |
|           1 |         326 | BP, SHELL, BASF, VITOL, DUPONT                                          |
|           2 |         318 | BLACKSTONE, CDPQ, SWISS LIFE, VISTA, DIGITALBRIDGE                      |
|           3 |         309 | CVC, CINVEN, NORDIC CAPITAL, CANDOVER, NOVO                             |
|           4 |         269 | KKR, TELEFONICA, TRITON, LIBERTY GLOBAL, INFRAVIA                       |
|           5 |         267 | TPG, TA ASSOCIATES, OAKTREE, APAX, BARCLAYS                             |
|           6 |         265 | ALLIANZ, BCI, OMERS, ABP, AIMCO                                         |
|           7 |         263 | PERMIRA, ADVENT, EURAZEO, EFMS, HG                                      |
|           8 |         263 | SIEMENS, PHILIPS, ERICSSON, THOMSON, HITACHI                            |
|           9 |         262 | BAIN CAPITAL, EQT, ADVENT INTERNATIONAL, BC PARTNERS, APOLLO MANAGEMENT |

## Top 15 companies by degree
| company       |   n_cases |   degree |   weighted_degree |   betweenness |
|:--------------|----------:|---------:|------------------:|--------------:|
| KKR           |       133 |      202 |               218 |        0.1259 |
| CVC           |       142 |      196 |               218 |        0.1139 |
| GOLDMAN SACHS |       108 |      181 |               215 |        0.1130 |
| BLACKSTONE    |        92 |      152 |               169 |        0.0835 |
| CARLYLE       |        96 |      141 |               158 |        0.0741 |
| MACQUARIE     |        71 |      132 |               160 |        0.0681 |
| ALLIANZ       |        57 |       96 |               108 |        0.0540 |
| SIEMENS       |        67 |       96 |               100 |        0.0571 |
| CINVEN        |        69 |       92 |               109 |        0.0329 |
| MITSUI        |        49 |       91 |                96 |        0.0381 |
| CPPIB         |        45 |       90 |               103 |        0.0469 |
| MITSUBISHI    |        50 |       85 |                97 |        0.0420 |
| OTPP          |        44 |       82 |               101 |        0.0397 |
| TPG           |        44 |       82 |                89 |        0.0249 |
| CDC           |        38 |       81 |                95 |        0.0305 |

## Top 15 companies by betweenness (approximate, 1000 sampled sources, largest component)
| company       |   n_cases |   degree |   weighted_degree |   betweenness |
|:--------------|----------:|---------:|------------------:|--------------:|
| KKR           |       133 |      202 |               218 |        0.1259 |
| CVC           |       142 |      196 |               218 |        0.1139 |
| GOLDMAN SACHS |       108 |      181 |               215 |        0.1130 |
| BLACKSTONE    |        92 |      152 |               169 |        0.0835 |
| CARLYLE       |        96 |      141 |               158 |        0.0741 |
| MACQUARIE     |        71 |      132 |               160 |        0.0681 |
| SIEMENS       |        67 |       96 |               100 |        0.0571 |
| ALLIANZ       |        57 |       96 |               108 |        0.0540 |
| CPPIB         |        45 |       90 |               103 |        0.0469 |
| PERMIRA       |        41 |       78 |                81 |        0.0434 |
| MITSUBISHI    |        50 |       85 |                97 |        0.0420 |
| 3I            |        47 |       78 |                82 |        0.0405 |
| OTPP          |        44 |       82 |               101 |        0.0397 |
| MITSUI        |        49 |       91 |                96 |        0.0381 |
| EDF           |        49 |       80 |                92 |        0.0346 |

## Snapshots
Cumulative: all cases from 1990 up to the end year. Window: cases inside the five-year window only.
2026 is a partial year.

| kind       |   start |   end |   cases |   companies |   links |   density |   mean_degree |   isolated |   components |   lcc_companies |   lcc_share |   avg_clustering |   transitivity |   max_degree | top_hub       |   communities |   modularity |   largest_community_share |
|:-----------|--------:|------:|--------:|------------:|--------:|----------:|--------------:|-----------:|-------------:|----------------:|------------:|-----------------:|---------------:|-------------:|:--------------|--------------:|-------------:|--------------------------:|
| cumulative |    1990 |  1990 |      11 |          22 |      11 |  0.0476   |          1    |          0 |           11 |               2 |       0.091 |            0     |          0     |            1 | AG            |             1 |        0     |                     1     |
| cumulative |    1990 |  1991 |      75 |         141 |      88 |  0.00892  |          1.25 |          3 |           62 |               6 |       0.043 |            0.14  |          0.6   |            5 | ELF           |             2 |        0.111 |                     0.667 |
| cumulative |    1990 |  1992 |     134 |         245 |     159 |  0.00532  |          1.3  |          4 |          102 |               8 |       0.033 |            0.155 |          0.515 |            5 | ELF           |             2 |        0.305 |                     0.625 |
| cumulative |    1990 |  1993 |     193 |         352 |     248 |  0.00401  |          1.41 |          4 |          138 |              11 |       0.031 |            0.203 |          0.533 |            7 | MANNESMANN    |             3 |        0.368 |                     0.455 |
| cumulative |    1990 |  1994 |     288 |         498 |     362 |  0.00293  |          1.45 |          7 |          188 |              16 |       0.032 |            0.209 |          0.524 |            7 | MANNESMANN    |             4 |        0.463 |                     0.312 |
| cumulative |    1990 |  1995 |     398 |         666 |     489 |  0.00221  |          1.47 |         13 |          245 |              22 |       0.033 |            0.2   |          0.454 |            7 | MANNESMANN    |             5 |        0.561 |                     0.318 |
| cumulative |    1990 |  1996 |     529 |         852 |     644 |  0.00178  |          1.51 |         22 |          296 |              57 |       0.067 |            0.197 |          0.393 |            8 | PHILIPS       |             7 |        0.738 |                     0.193 |
| cumulative |    1990 |  1997 |     697 |        1106 |     898 |  0.00147  |          1.62 |         28 |          351 |              93 |       0.084 |            0.223 |          0.346 |           13 | BT            |            10 |        0.775 |                     0.14  |
| cumulative |    1990 |  1998 |     919 |        1409 |    1208 |  0.00122  |          1.71 |         32 |          401 |             146 |       0.104 |            0.238 |          0.308 |           14 | BT            |            13 |        0.819 |                     0.123 |
| cumulative |    1990 |  1999 |    1198 |        1784 |    1579 |  0.000993 |          1.77 |         36 |          467 |             361 |       0.202 |            0.237 |          0.258 |           19 | BT            |            18 |        0.877 |                     0.097 |
| cumulative |    1990 |  2000 |    1528 |        2253 |    2192 |  0.000864 |          1.95 |         37 |          515 |             651 |       0.289 |            0.275 |          0.255 |           31 | DEUTSCHE BANK |            28 |        0.891 |                     0.074 |
| cumulative |    1990 |  2001 |    1863 |        2701 |    2730 |  0.000749 |          2.02 |         39 |          560 |             967 |       0.358 |            0.291 |          0.234 |           36 | SIEMENS       |            30 |        0.902 |                     0.073 |
| cumulative |    1990 |  2002 |    2141 |        3099 |    3204 |  0.000667 |          2.07 |         39 |          619 |            1235 |       0.399 |            0.304 |          0.224 |           43 | SIEMENS       |            33 |        0.908 |                     0.058 |
| cumulative |    1990 |  2003 |    2353 |        3392 |    3567 |  0.00062  |          2.1  |         39 |          652 |            1460 |       0.43  |            0.311 |          0.214 |           47 | SIEMENS       |            36 |        0.907 |                     0.061 |
| cumulative |    1990 |  2004 |    2598 |        3709 |    3995 |  0.000581 |          2.15 |         38 |          665 |            1740 |       0.469 |            0.322 |          0.201 |           52 | SIEMENS       |            42 |        0.907 |                     0.055 |
| cumulative |    1990 |  2005 |    2917 |        4113 |    4519 |  0.000534 |          2.2  |         38 |          696 |            2087 |       0.507 |            0.32  |          0.181 |           56 | SIEMENS       |            42 |        0.908 |                     0.056 |
| cumulative |    1990 |  2006 |    3271 |        4574 |    5137 |  0.000491 |          2.25 |         38 |          735 |            2533 |       0.554 |            0.329 |          0.166 |           61 | CVC           |            47 |        0.905 |                     0.055 |
| cumulative |    1990 |  2007 |    3673 |        5080 |    5773 |  0.000447 |          2.27 |         38 |          793 |            2908 |       0.572 |            0.327 |          0.151 |           70 | CVC           |            47 |        0.899 |                     0.053 |
| cumulative |    1990 |  2008 |    4023 |        5542 |    6382 |  0.000416 |          2.3  |         40 |          838 |            3265 |       0.589 |            0.331 |          0.148 |           73 | CVC           |            47 |        0.9   |                     0.047 |
| cumulative |    1990 |  2009 |    4282 |        5912 |    6887 |  0.000394 |          2.33 |         40 |          888 |            3504 |       0.593 |            0.342 |          0.149 |           74 | CVC           |            47 |        0.897 |                     0.039 |
| cumulative |    1990 |  2010 |    4555 |        6292 |    7403 |  0.000374 |          2.35 |         39 |          926 |            3767 |       0.599 |            0.351 |          0.146 |           84 | CVC           |            50 |        0.897 |                     0.037 |
| cumulative |    1990 |  2011 |    4870 |        6763 |    8107 |  0.000355 |          2.4  |         39 |          978 |            4084 |       0.604 |            0.363 |          0.148 |           89 | CVC           |            57 |        0.895 |                     0.038 |
| cumulative |    1990 |  2012 |    5151 |        7186 |    8685 |  0.000336 |          2.42 |         40 |         1040 |            4364 |       0.607 |            0.371 |          0.147 |           92 | CVC           |            56 |        0.894 |                     0.043 |
| cumulative |    1990 |  2013 |    5428 |        7593 |    9273 |  0.000322 |          2.44 |         40 |         1076 |            4713 |       0.621 |            0.38  |          0.139 |          106 | GOLDMAN SACHS |            55 |        0.893 |                     0.042 |
| cumulative |    1990 |  2014 |    5728 |        8028 |    9941 |  0.000309 |          2.48 |         39 |         1108 |            5077 |       0.632 |            0.389 |          0.137 |          109 | GOLDMAN SACHS |            60 |        0.893 |                     0.047 |
| cumulative |    1990 |  2015 |    6068 |        8502 |   10614 |  0.000294 |          2.5  |         39 |         1159 |            5405 |       0.636 |            0.391 |          0.134 |          118 | GOLDMAN SACHS |            61 |        0.89  |                     0.054 |
| cumulative |    1990 |  2016 |    6455 |        9021 |   11374 |  0.00028  |          2.52 |         38 |         1209 |            5788 |       0.642 |            0.395 |          0.128 |          123 | GOLDMAN SACHS |            64 |        0.886 |                     0.057 |
| cumulative |    1990 |  2017 |    6855 |        9551 |   12277 |  0.000269 |          2.57 |         39 |         1256 |            6170 |       0.646 |            0.402 |          0.122 |          130 | GOLDMAN SACHS |            59 |        0.877 |                     0.05  |
| cumulative |    1990 |  2018 |    7265 |       10097 |   13148 |  0.000258 |          2.6  |         39 |         1299 |            6624 |       0.656 |            0.407 |          0.116 |          140 | GOLDMAN SACHS |            60 |        0.874 |                     0.041 |
| cumulative |    1990 |  2019 |    7684 |       10656 |   14112 |  0.000249 |          2.65 |         39 |         1333 |            7099 |       0.666 |            0.414 |          0.115 |          141 | GOLDMAN SACHS |            61 |        0.869 |                     0.045 |
| cumulative |    1990 |  2020 |    8035 |       11190 |   14939 |  0.000239 |          2.67 |         37 |         1389 |            7446 |       0.665 |            0.422 |          0.112 |          148 | GOLDMAN SACHS |            61 |        0.866 |                     0.045 |
| cumulative |    1990 |  2021 |    8468 |       11759 |   15993 |  0.000231 |          2.72 |         37 |         1415 |            7954 |       0.676 |            0.43  |          0.106 |          168 | GOLDMAN SACHS |            59 |        0.859 |                     0.05  |
| cumulative |    1990 |  2022 |    8824 |       12251 |   16907 |  0.000225 |          2.76 |         37 |         1448 |            8330 |       0.68  |            0.438 |          0.102 |          172 | GOLDMAN SACHS |            60 |        0.854 |                     0.046 |
| cumulative |    1990 |  2023 |    9201 |       12803 |   17891 |  0.000218 |          2.79 |         37 |         1489 |            8757 |       0.684 |            0.446 |          0.101 |          178 | GOLDMAN SACHS |            61 |        0.848 |                     0.05  |
| cumulative |    1990 |  2024 |    9593 |       13329 |   18779 |  0.000211 |          2.82 |         37 |         1510 |            9198 |       0.69  |            0.451 |          0.097 |          183 | CVC           |            68 |        0.846 |                     0.054 |
| cumulative |    1990 |  2025 |    9979 |       13833 |   19664 |  0.000206 |          2.84 |         37 |         1534 |            9642 |       0.697 |            0.455 |          0.093 |          196 | KKR           |            64 |        0.843 |                     0.046 |
| cumulative |    1990 |  2026 |   10169 |       14072 |   20146 |  0.000203 |          2.86 |         37 |         1533 |            9891 |       0.703 |            0.458 |          0.092 |          202 | KKR           |            70 |        0.841 |                     0.043 |
| window     |    1990 |  1994 |     288 |         498 |     362 |  0.00293  |          1.45 |          7 |          188 |              16 |       0.032 |            0.209 |          0.524 |            7 | MANNESMANN    |             4 |        0.463 |                     0.312 |
| window     |    1995 |  1999 |     910 |        1454 |    1229 |  0.00116  |          1.69 |         29 |          428 |             181 |       0.124 |            0.243 |          0.309 |           18 | BT            |            12 |        0.84  |                     0.122 |
| window     |    2000 |  2004 |    1400 |        2354 |    2443 |  0.000882 |          2.08 |          7 |          533 |             650 |       0.276 |            0.385 |          0.3   |           38 | SIEMENS       |            27 |        0.886 |                     0.089 |
| window     |    2005 |  2009 |    1684 |        2818 |    2917 |  0.000735 |          2.07 |          2 |          630 |             687 |       0.244 |            0.37  |          0.268 |           47 | GOLDMAN SACHS |            22 |        0.886 |                     0.095 |
| window     |    2010 |  2014 |    1446 |        2800 |    3092 |  0.000789 |          2.21 |          1 |          680 |             616 |       0.22  |            0.491 |          0.344 |           40 | MITSUBISHI    |            20 |        0.891 |                     0.099 |
| window     |    2015 |  2019 |    1956 |        3537 |    4245 |  0.000679 |          2.4  |          1 |          738 |            1223 |       0.346 |            0.477 |          0.242 |           58 | KKR           |            30 |        0.863 |                     0.078 |
| window     |    2020 |  2024 |    1909 |        3627 |    4806 |  0.000731 |          2.65 |          0 |          679 |            1545 |       0.426 |            0.578 |          0.23  |           66 | KKR           |            30 |        0.835 |                     0.07  |
| window     |    2025 |  2026 |     576 |        1251 |    1431 |  0.00183  |          2.29 |          0 |          312 |             156 |       0.125 |            0.574 |          0.448 |           22 | KKR           |            10 |        0.806 |                     0.179 |

## Biggest hubs of each five-year window (degree inside the window)
|   rank | 1990-1994   | 1995-1999     | 2000-2004     | 2005-2009     | 2010-2014     | 2015-2019   | 2020-2024   | 2025-2026   |
|-------:|:------------|:--------------|:--------------|:--------------|:--------------|:------------|:------------|:------------|
|      1 | MANNESMANN  | BT            | SIEMENS       | GOLDMAN SACHS | MITSUBISHI    | KKR         | KKR         | KKR         |
|      2 | PHILIPS     | SIEMENS       | CVC           | CVC           | GOLDMAN SACHS | CPPIB       | MACQUARIE   | BROOKFIELD  |
|      3 | ELF         | BERTELSMANN   | GOLDMAN SACHS | DEUTSCHE BANK | CARLYLE       | ENGIE       | CVC         | BCI         |
|      4 | THOMSON     | DEUTSCHE BANK | 3I            | 3I            | KKR           | CARLYLE     | BLACKSTONE  | BLACKSTONE  |
|      5 | VIAG        | HOECHST       | CINVEN        | GE            | GDF SUEZ      | MACQUARIE   | OTPP        | CVC         |

## Community stability between cumulative snapshots five years apart
NMI of the Louvain partitions on the companies present in both giant components (1 = identical).

|   from |   to |   shared_companies |   nmi |
|-------:|-----:|-------------------:|------:|
|   2000 | 2005 |                651 | 0.859 |
|   2005 | 2010 |              2,087 | 0.791 |
|   2010 | 2015 |              3,767 | 0.769 |
|   2015 | 2020 |              5,405 | 0.757 |
|   2020 | 2025 |              7,446 | 0.746 |
