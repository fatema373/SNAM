# Feasibility of next-year first-time pair prediction

Positives = pairs first co-participating in the target year where both companies
appeared in some case up to the cutoff. Coverage = positives / all new pairs.
History starts in 1990; target years run from 1991 through 2026. Target year 2026 is partial.
Available-period totals include 2026; complete-period totals stop at 2025.
Repeat pairs are shown separately and are not first-time positives. This feasibility step counts events; it does not train a model.

## Summary
- positives, all available target years: 2,689
- new pairs, all available target years: 20,135
- repeat pair-year occurrences, all available target years: 746
- pooled coverage, all available target years: 0.134
- pooled common-neighbour share, all available target years: 0.105
- pooled same-component share, all available target years: 0.617
- pooled hub share (>= 10 prior cases), all available target years: 0.433
- positives, all complete target years: 2,594
- new pairs, all complete target years: 19,653
- repeat pair-year occurrences, all complete target years: 708
- pooled coverage, all complete target years: 0.132
- pooled common-neighbour share, all complete target years: 0.104
- pooled same-component share, all complete target years: 0.614
- pooled hub share (>= 10 prior cases), all complete target years: 0.427
- positives in 2025 (complete year): 157
- candidates at 2024 cutoff: 88,805,677
- positives in 2026 (partial year): 95
- candidates at 2025 cutoff: 95,649,364

## By year
|   target_year | partial_year   |   seen_companies |   candidates |   new_pairs |   repeat_pairs |   positives |   coverage |   base_rate |   pos_same_component |   pos_common_neighbour |   pos_with_hub |
|--------------:|:---------------|-----------------:|-------------:|------------:|---------------:|------------:|-----------:|------------:|---------------------:|-----------------------:|---------------:|
|          1991 | False          |               22 |          220 |          77 |              0 |           0 |      0.000 |    0.00e+00 |              nan     |                nan     |        nan     |
|          1992 | False          |              141 |         9782 |          71 |              0 |           2 |      0.028 |    2.04e-04 |                0.000 |                  0.000 |          0.000 |
|          1993 | False          |              245 |        29731 |          89 |              3 |           1 |      0.011 |    3.36e-05 |                0.000 |                  0.000 |          0.000 |
|          1994 | False          |              352 |        61528 |         114 |              4 |           2 |      0.018 |    3.25e-05 |                0.000 |                  0.000 |          0.000 |
|          1995 | False          |              498 |       123391 |         127 |              5 |           4 |      0.031 |    3.24e-05 |                0.000 |                  0.000 |          0.000 |
|          1996 | False          |              666 |       220956 |         155 |              5 |           6 |      0.039 |    2.72e-05 |                0.000 |                  0.000 |          0.000 |
|          1997 | False          |              852 |       361882 |         254 |              5 |          16 |      0.063 |    4.42e-05 |                0.062 |                  0.062 |          0.000 |
|          1998 | False          |             1106 |       610167 |         310 |              5 |          30 |      0.097 |    4.92e-05 |                0.100 |                  0.067 |          0.000 |
|          1999 | False          |             1409 |       990728 |         371 |              7 |          37 |      0.100 |    3.73e-05 |                0.027 |                  0.000 |          0.081 |
|          2000 | False          |             1784 |      1588857 |         613 |             10 |          56 |      0.091 |    3.52e-05 |                0.268 |                  0.018 |          0.232 |
|          2001 | False          |             2253 |      2534686 |         538 |             13 |          51 |      0.095 |    2.01e-05 |                0.157 |                  0.000 |          0.078 |
|          2002 | False          |             2701 |      3643620 |         474 |             17 |          45 |      0.095 |    1.24e-05 |                0.356 |                  0.156 |          0.089 |
|          2003 | False          |             3099 |      4797147 |         363 |             11 |          34 |      0.094 |    7.09e-06 |                0.382 |                  0.000 |          0.176 |
|          2004 | False          |             3392 |      5747569 |         428 |             14 |          60 |      0.140 |    1.04e-05 |                0.333 |                  0.067 |          0.183 |
|          2005 | False          |             3709 |      6872491 |         524 |              7 |          69 |      0.132 |    1.00e-05 |                0.333 |                  0.014 |          0.391 |
|          2006 | False          |             4113 |      8451809 |         618 |             10 |          78 |      0.126 |    9.23e-06 |                0.487 |                  0.026 |          0.295 |
|          2007 | False          |             4574 |     10453314 |         636 |             11 |         108 |      0.170 |    1.03e-05 |                0.500 |                  0.065 |          0.370 |
|          2008 | False          |             5080 |     12894887 |         609 |             17 |          70 |      0.115 |    5.43e-06 |                0.457 |                  0.057 |          0.243 |
|          2009 | False          |             5542 |     15347729 |         505 |             15 |          66 |      0.131 |    4.30e-06 |                0.530 |                  0.121 |          0.288 |
|          2010 | False          |             5912 |     17466029 |         516 |             14 |          62 |      0.120 |    3.55e-06 |                0.516 |                  0.048 |          0.339 |
|          2011 | False          |             6292 |     19784083 |         704 |             11 |          80 |      0.114 |    4.04e-06 |                0.562 |                  0.062 |          0.412 |
|          2012 | False          |             6763 |     22857596 |         578 |             22 |          61 |      0.106 |    2.67e-06 |                0.754 |                  0.164 |          0.475 |
|          2013 | False          |             7186 |     25807020 |         588 |             16 |          59 |      0.100 |    2.29e-06 |                0.559 |                  0.051 |          0.525 |
|          2014 | False          |             7593 |     28813755 |         668 |             18 |          74 |      0.111 |    2.57e-06 |                0.581 |                  0.054 |          0.365 |
|          2015 | False          |             8028 |     32210437 |         673 |             16 |          81 |      0.120 |    2.51e-06 |                0.630 |                  0.086 |          0.432 |
|          2016 | False          |             8502 |     36127137 |         760 |             21 |         108 |      0.142 |    2.99e-06 |                0.704 |                  0.102 |          0.491 |
|          2017 | False          |             9021 |     40673336 |         903 |             41 |         160 |      0.177 |    3.93e-06 |                0.769 |                  0.087 |          0.463 |
|          2018 | False          |             9551 |     45593748 |         871 |             51 |         158 |      0.181 |    3.47e-06 |                0.646 |                  0.070 |          0.392 |
|          2019 | False          |            10097 |     50956508 |         964 |             50 |         156 |      0.162 |    3.06e-06 |                0.724 |                  0.077 |          0.481 |
|          2020 | False          |            10656 |     56755728 |         827 |             33 |         106 |      0.128 |    1.87e-06 |                0.726 |                  0.094 |          0.519 |
|          2021 | False          |            11190 |     62587516 |        1054 |             54 |         184 |      0.175 |    2.94e-06 |                0.783 |                  0.223 |          0.620 |
|          2022 | False          |            11759 |     69115168 |         914 |             86 |         153 |      0.167 |    2.21e-06 |                0.850 |                  0.216 |          0.614 |
|          2023 | False          |            12251 |     75020468 |         984 |             41 |         140 |      0.142 |    1.87e-06 |                0.779 |                  0.164 |          0.571 |
|          2024 | False          |            12803 |     81934112 |         888 |             37 |         120 |      0.135 |    1.46e-06 |                0.767 |                  0.225 |          0.600 |
|          2025 | False          |            13329 |     88805677 |         885 |             38 |         157 |      0.177 |    1.77e-06 |                0.745 |                  0.121 |          0.541 |
|          2026 | True           |            13833 |     95649364 |         482 |             38 |          95 |      0.197 |    9.93e-07 |                0.695 |                  0.137 |          0.600 |
