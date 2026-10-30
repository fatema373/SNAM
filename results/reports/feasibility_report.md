# Feasibility of next-year first-time pair prediction

Positives = pairs first co-participating in the target year where both companies
appeared in some case up to the cutoff. Coverage = positives / all new pairs.
History starts in 1990; target years run from 1991 through 2026. Target year 2026 is partial.
Available-period totals include 2026; complete-period totals stop at 2025.
Repeat pairs are shown separately and are not first-time positives. This feasibility step counts events; it does not train a model.

## Summary
- positives, all available target years: 2,763
- new pairs, all available target years: 22,824
- repeat pair-year occurrences, all available target years: 766
- pooled coverage, all available target years: 0.121
- pooled common-neighbour share, all available target years: 0.098
- pooled same-component share, all available target years: 0.625
- pooled hub share (>= 10 prior cases), all available target years: 0.400
- positives, all complete target years: 2,671
- new pairs, all complete target years: 22,352
- repeat pair-year occurrences, all complete target years: 729
- pooled coverage, all complete target years: 0.119
- pooled common-neighbour share, all complete target years: 0.097
- pooled same-component share, all complete target years: 0.621
- pooled hub share (>= 10 prior cases), all complete target years: 0.393
- positives in 2025 (complete year): 151
- candidates at 2024 cutoff: 99,898,816
- positives in 2026 (partial year): 92
- candidates at 2025 cutoff: 107,135,117

## By year
|   target_year | partial_year   |   seen_companies |   candidates |   new_pairs |   repeat_pairs |   positives |   coverage |   base_rate |   pos_same_component |   pos_common_neighbour |   pos_with_hub |
|--------------:|:---------------|-----------------:|-------------:|------------:|---------------:|------------:|-----------:|------------:|---------------------:|-----------------------:|---------------:|
|          1991 | False          |               22 |          220 |          77 |              0 |           0 |      0.000 |    0.00e+00 |              nan     |                nan     |        nan     |
|          1992 | False          |              141 |         9782 |          71 |              0 |           2 |      0.028 |    2.04e-04 |                0.000 |                  0.000 |          0.000 |
|          1993 | False          |              245 |        29731 |          89 |              3 |           1 |      0.011 |    3.36e-05 |                0.000 |                  0.000 |          0.000 |
|          1994 | False          |              352 |        61528 |         113 |              4 |           2 |      0.018 |    3.25e-05 |                0.000 |                  0.000 |          0.000 |
|          1995 | False          |              497 |       122895 |         128 |              5 |           4 |      0.031 |    3.25e-05 |                0.000 |                  0.000 |          0.000 |
|          1996 | False          |              666 |       220956 |         167 |              6 |           6 |      0.036 |    2.72e-05 |                0.000 |                  0.000 |          0.000 |
|          1997 | False          |              855 |       364429 |         374 |              4 |          18 |      0.048 |    4.94e-05 |                0.056 |                  0.056 |          0.000 |
|          1998 | False          |             1142 |       650481 |         358 |              5 |          32 |      0.089 |    4.92e-05 |                0.125 |                  0.062 |          0.000 |
|          1999 | False          |             1458 |      1060765 |         395 |              9 |          36 |      0.091 |    3.39e-05 |                0.000 |                  0.000 |          0.111 |
|          2000 | False          |             1841 |      1691937 |         648 |             10 |          61 |      0.094 |    3.61e-05 |                0.246 |                  0.033 |          0.197 |
|          2001 | False          |             2319 |      2685290 |         571 |             12 |          52 |      0.091 |    1.94e-05 |                0.192 |                  0.000 |          0.077 |
|          2002 | False          |             2778 |      3854251 |         589 |             18 |          47 |      0.080 |    1.22e-05 |                0.404 |                  0.170 |          0.064 |
|          2003 | False          |             3211 |      5150064 |         460 |             14 |          37 |      0.080 |    7.18e-06 |                0.459 |                  0.000 |          0.108 |
|          2004 | False          |             3530 |      6224634 |         458 |             14 |          57 |      0.124 |    9.16e-06 |                0.386 |                  0.053 |          0.175 |
|          2005 | False          |             3861 |      7447221 |         675 |              7 |          77 |      0.114 |    1.03e-05 |                0.364 |                  0.026 |          0.312 |
|          2006 | False          |             4309 |      9276402 |         979 |             12 |          99 |      0.101 |    1.07e-05 |                0.505 |                  0.040 |          0.212 |
|          2007 | False          |             4873 |     11864465 |        1022 |             15 |         133 |      0.130 |    1.12e-05 |                0.571 |                  0.060 |          0.346 |
|          2008 | False          |             5483 |     15021718 |         893 |             22 |          93 |      0.104 |    6.19e-06 |                0.452 |                  0.086 |          0.204 |
|          2009 | False          |             6032 |     18181418 |         706 |             14 |          71 |      0.101 |    3.91e-06 |                0.535 |                  0.127 |          0.282 |
|          2010 | False          |             6469 |     20911962 |         733 |             15 |          75 |      0.102 |    3.59e-06 |                0.520 |                  0.027 |          0.267 |
|          2011 | False          |             6905 |     23826543 |         893 |             13 |          78 |      0.087 |    3.27e-06 |                0.603 |                  0.077 |          0.397 |
|          2012 | False          |             7426 |     27558615 |         767 |             25 |          69 |      0.090 |    2.50e-06 |                0.710 |                  0.116 |          0.435 |
|          2013 | False          |             7897 |     31166179 |         666 |             23 |          59 |      0.089 |    1.89e-06 |                0.492 |                  0.034 |          0.458 |
|          2014 | False          |             8329 |     34670113 |         817 |             22 |          75 |      0.092 |    2.16e-06 |                0.627 |                  0.067 |          0.320 |
|          2015 | False          |             8809 |     38782176 |         785 |             14 |          88 |      0.112 |    2.27e-06 |                0.727 |                  0.080 |          0.409 |
|          2016 | False          |             9321 |     43422415 |         809 |             22 |         103 |      0.127 |    2.37e-06 |                0.757 |                  0.097 |          0.466 |
|          2017 | False          |             9855 |     48541331 |         898 |             43 |         156 |      0.174 |    3.21e-06 |                0.744 |                  0.071 |          0.455 |
|          2018 | False          |            10384 |     53893384 |         850 |             52 |         159 |      0.187 |    2.95e-06 |                0.711 |                  0.069 |          0.365 |
|          2019 | False          |            10925 |     59656348 |         952 |             51 |         152 |      0.160 |    2.55e-06 |                0.757 |                  0.086 |          0.474 |
|          2020 | False          |            11482 |     65895467 |         813 |             34 |         106 |      0.130 |    1.61e-06 |                0.698 |                  0.085 |          0.509 |
|          2021 | False          |            12010 |     72096278 |        1024 |             52 |         171 |      0.167 |    2.37e-06 |                0.807 |                  0.199 |          0.591 |
|          2022 | False          |            12579 |     79090540 |         886 |             83 |         145 |      0.164 |    1.83e-06 |                0.841 |                  0.200 |          0.593 |
|          2023 | False          |            13070 |     85386238 |         966 |             40 |         140 |      0.145 |    1.64e-06 |                0.814 |                  0.136 |          0.571 |
|          2024 | False          |            13615 |     92656662 |         857 |             33 |         116 |      0.135 |    1.25e-06 |                0.733 |                  0.216 |          0.569 |
|          2025 | False          |            14137 |     99898816 |         863 |             33 |         151 |      0.175 |    1.51e-06 |                0.715 |                  0.132 |          0.530 |
|          2026 | True           |            14640 |    107135117 |         472 |             37 |          92 |      0.195 |    8.59e-07 |                0.728 |                  0.141 |          0.576 |
