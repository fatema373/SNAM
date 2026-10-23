# Company network

Two companies are linked when they appear in the same EC merger case.

## Case-company (bipartite) graph
- Case nodes: 10,328
- Company nodes: 14,262
- Participation edges: 25,486
- Connected components: 1,570
- Largest component: 18,116 nodes (73.7% of case and company nodes)

## Company co-participation network (projection)
- Companies (nodes): 14,262
- Links (distinct company pairs): 20,404
- Links shared in 2+ cases: 859 (max 22 cases)
- Density: 2.01e-04
- Mean degree: 2.86 (median 2, max 208)
- Isolated companies (only in single-company cases): 38
- Connected components: 1,570
- Largest component: 9,947 companies (69.7%)
- Second largest component: 19 companies
- Average clustering coefficient: 0.457
- Transitivity (global clustering): 0.088
- Degree assortativity: -0.036
- Diameter of largest component (approximate lower bound): 21

## Communities (Louvain, weighted, largest component)
- Communities: 65
- Modularity: 0.840
- Seed: 42

|   community |   companies | largest members (by degree)                                 |
|------------:|------------:|:------------------------------------------------------------|
|           0 |         487 | CDC, EDF, ENGIE, AXA, BNP PARIBAS                           |
|           1 |         300 | TPG, NORDIC CAPITAL, TA ASSOCIATES, OAKTREE, PARTNERS       |
|           2 |         296 | WARBURG PINCUS, PSP, SANTANDER, AVIVA, BANCO SANTANDER      |
|           3 |         289 | GOLDMAN SACHS, DEUTSCHE BANK, BARCLAYS, CERBERUS, LONE STAR |
|           4 |         288 | ALLIANZ, CPPIB, OTPP, BCI, OMERS                            |
|           5 |         284 | ADVENT, BAIN CAPITAL, EURAZEO, EFMS, HG                     |
|           6 |         265 | GE, SHELL, BASF, VITOL, HOECHST                             |
|           7 |         259 | INEOS, PHILIPS, ERICSSON, THALES, ALCATEL                   |
|           8 |         258 | KKR, TELEFONICA, TRITON, LIBERTY GLOBAL, INFRAVIA           |
|           9 |         256 | CVC, CINVEN, CANDOVER, CHARTERHOUSE, CKI                    |

## Top 15 companies by degree
| company       |   n_cases |   degree |   weighted_degree |   betweenness |
|:--------------|----------:|---------:|------------------:|--------------:|
| CVC           |       154 |      208 |               233 |        0.1137 |
| KKR           |       136 |      204 |               221 |        0.1307 |
| GOLDMAN SACHS |       108 |      181 |               215 |        0.1217 |
| BLACKSTONE    |        92 |      152 |               169 |        0.0837 |
| CARLYLE       |        97 |      142 |               160 |        0.0663 |
| MACQUARIE     |        70 |      133 |               160 |        0.0641 |
| APOLLO        |        92 |      121 |               128 |        0.0514 |
| ADVENT        |        76 |      100 |               110 |        0.0293 |
| SIEMENS       |        68 |      100 |               105 |        0.0530 |
| ALLIANZ       |        57 |       97 |               108 |        0.0460 |
| CINVEN        |        72 |       96 |               114 |        0.0285 |
| BAIN CAPITAL  |        69 |       93 |               102 |        0.0345 |
| MITSUI        |        49 |       91 |                96 |        0.0362 |
| CPPIB         |        45 |       90 |               103 |        0.0410 |
| TPG           |        48 |       88 |                95 |        0.0333 |

## Top 15 companies by betweenness (approximate, 1000 sampled sources, largest component)
| company       |   n_cases |   degree |   weighted_degree |   betweenness |
|:--------------|----------:|---------:|------------------:|--------------:|
| KKR           |       136 |      204 |               221 |        0.1307 |
| GOLDMAN SACHS |       108 |      181 |               215 |        0.1217 |
| CVC           |       154 |      208 |               233 |        0.1137 |
| BLACKSTONE    |        92 |      152 |               169 |        0.0837 |
| CARLYLE       |        97 |      142 |               160 |        0.0663 |
| MACQUARIE     |        70 |      133 |               160 |        0.0641 |
| SIEMENS       |        68 |      100 |               105 |        0.0530 |
| APOLLO        |        92 |      121 |               128 |        0.0514 |
| PAI           |        60 |       78 |                83 |        0.0481 |
| ALLIANZ       |        57 |       97 |               108 |        0.0460 |
| PERMIRA       |        41 |       78 |                81 |        0.0429 |
| MITSUBISHI    |        50 |       85 |                97 |        0.0414 |
| 3I            |        48 |       80 |                84 |        0.0411 |
| CPPIB         |        45 |       90 |               103 |        0.0410 |
| MITSUI        |        49 |       91 |                96 |        0.0362 |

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
| cumulative |    1990 |  1995 |     398 |         666 |     486 |  0.00219  |          1.46 |         14 |          247 |              22 |       0.033 |            0.197 |          0.459 |
| cumulative |    1990 |  1996 |     529 |         853 |     641 |  0.00176  |          1.5  |         23 |          299 |              57 |       0.067 |            0.194 |          0.399 |
| cumulative |    1990 |  1997 |     698 |        1111 |     900 |  0.00146  |          1.62 |         28 |          354 |              93 |       0.084 |            0.225 |          0.346 |
| cumulative |    1990 |  1998 |     920 |        1421 |    1224 |  0.00121  |          1.72 |         32 |          407 |             137 |       0.096 |            0.241 |          0.318 |
| cumulative |    1990 |  1999 |    1200 |        1795 |    1597 |  0.000992 |          1.78 |         36 |          470 |             365 |       0.203 |            0.239 |          0.264 |
| cumulative |    1990 |  2000 |    1529 |        2262 |    2209 |  0.000864 |          1.95 |         37 |          517 |             692 |       0.306 |            0.277 |          0.256 |
| cumulative |    1990 |  2001 |    1866 |        2715 |    2751 |  0.000747 |          2.03 |         39 |          564 |            1058 |       0.39  |            0.293 |          0.234 |
| cumulative |    1990 |  2002 |    2143 |        3112 |    3223 |  0.000666 |          2.07 |         39 |          624 |            1245 |       0.4   |            0.305 |          0.222 |
| cumulative |    1990 |  2003 |    2355 |        3406 |    3586 |  0.000618 |          2.11 |         39 |          659 |            1469 |       0.431 |            0.312 |          0.213 |
| cumulative |    1990 |  2004 |    2606 |        3731 |    4032 |  0.000579 |          2.16 |         38 |          672 |            1760 |       0.472 |            0.324 |          0.2   |
| cumulative |    1990 |  2005 |    2937 |        4154 |    4574 |  0.00053  |          2.2  |         38 |          707 |            2118 |       0.51  |            0.322 |          0.18  |
| cumulative |    1990 |  2006 |    3306 |        4633 |    5213 |  0.000486 |          2.25 |         38 |          750 |            2546 |       0.55  |            0.331 |          0.164 |
| cumulative |    1990 |  2007 |    3711 |        5138 |    5852 |  0.000443 |          2.28 |         38 |          804 |            2931 |       0.57  |            0.329 |          0.149 |
| cumulative |    1990 |  2008 |    4070 |        5617 |    6474 |  0.00041  |          2.31 |         40 |          856 |            3294 |       0.586 |            0.333 |          0.145 |
| cumulative |    1990 |  2009 |    4336 |        5997 |    6993 |  0.000389 |          2.33 |         40 |          905 |            3544 |       0.591 |            0.344 |          0.146 |
| cumulative |    1990 |  2010 |    4616 |        6381 |    7522 |  0.00037  |          2.36 |         39 |          941 |            3815 |       0.598 |            0.352 |          0.143 |
| cumulative |    1990 |  2011 |    4935 |        6853 |    8230 |  0.000351 |          2.4  |         39 |          991 |            4144 |       0.605 |            0.363 |          0.145 |
| cumulative |    1990 |  2012 |    5230 |        7303 |    8841 |  0.000332 |          2.42 |         40 |         1056 |            4433 |       0.607 |            0.372 |          0.144 |
| cumulative |    1990 |  2013 |    5514 |        7722 |    9440 |  0.000317 |          2.44 |         40 |         1097 |            4776 |       0.618 |            0.381 |          0.136 |
| cumulative |    1990 |  2014 |    5829 |        8170 |   10133 |  0.000304 |          2.48 |         39 |         1131 |            5146 |       0.63  |            0.389 |          0.134 |
| cumulative |    1990 |  2015 |    6171 |        8643 |   10804 |  0.000289 |          2.5  |         40 |         1182 |            5468 |       0.633 |            0.392 |          0.13  |
| cumulative |    1990 |  2016 |    6546 |        9155 |   11554 |  0.000276 |          2.52 |         39 |         1234 |            5834 |       0.637 |            0.395 |          0.125 |
| cumulative |    1990 |  2017 |    6934 |        9672 |   12410 |  0.000265 |          2.57 |         40 |         1286 |            6201 |       0.641 |            0.403 |          0.118 |
| cumulative |    1990 |  2018 |    7353 |       10207 |   13263 |  0.000255 |          2.6  |         40 |         1323 |            6622 |       0.649 |            0.406 |          0.111 |
| cumulative |    1990 |  2019 |    7743 |       10724 |   14180 |  0.000247 |          2.64 |         40 |         1354 |            7072 |       0.659 |            0.413 |          0.11  |
| cumulative |    1990 |  2020 |    8113 |       11270 |   15034 |  0.000237 |          2.67 |         39 |         1412 |            7439 |       0.66  |            0.421 |          0.107 |
| cumulative |    1990 |  2021 |    8530 |       11819 |   16013 |  0.000229 |          2.71 |         38 |         1437 |            7925 |       0.671 |            0.428 |          0.101 |
| cumulative |    1990 |  2022 |    8909 |       12335 |   16996 |  0.000223 |          2.76 |         38 |         1469 |            8322 |       0.675 |            0.436 |          0.098 |
| cumulative |    1990 |  2023 |    9275 |       12874 |   17951 |  0.000217 |          2.79 |         38 |         1511 |            8748 |       0.68  |            0.444 |          0.097 |
| cumulative |    1990 |  2024 |    9673 |       13423 |   18877 |  0.00021  |          2.81 |         38 |         1544 |            9183 |       0.684 |            0.45  |          0.092 |
| cumulative |    1990 |  2025 |   10063 |       13932 |   19770 |  0.000204 |          2.84 |         38 |         1570 |            9607 |       0.69  |            0.454 |          0.09  |
| cumulative |    1990 |  2026 |   10328 |       14262 |   20404 |  0.000201 |          2.86 |         38 |         1570 |            9947 |       0.697 |            0.457 |          0.088 |
| window     |    1990 |  1994 |     288 |         498 |     362 |  0.00293  |          1.45 |          7 |          188 |              16 |       0.032 |            0.209 |          0.524 |
| window     |    1995 |  1999 |     912 |        1461 |    1246 |  0.00117  |          1.71 |         29 |          428 |             185 |       0.127 |            0.247 |          0.317 |
| window     |    2000 |  2004 |    1406 |        2365 |    2462 |  0.000881 |          2.08 |          7 |          535 |             647 |       0.274 |            0.387 |          0.297 |
| window     |    2005 |  2009 |    1730 |        2888 |    2986 |  0.000716 |          2.07 |          2 |          647 |             698 |       0.242 |            0.371 |          0.262 |
| window     |    2010 |  2014 |    1493 |        2872 |    3184 |  0.000772 |          2.22 |          1 |          690 |             653 |       0.227 |            0.49  |          0.335 |
| window     |    2015 |  2019 |    1914 |        3455 |    4121 |  0.000691 |          2.39 |          2 |          739 |            1135 |       0.329 |            0.474 |          0.237 |
| window     |    2020 |  2024 |    1930 |        3640 |    4852 |  0.000733 |          2.67 |          0 |          681 |            1589 |       0.437 |            0.579 |          0.223 |
| window     |    2025 |  2026 |     655 |        1395 |    1594 |  0.00164  |          2.29 |          0 |          344 |             262 |       0.188 |            0.56  |          0.441 |
