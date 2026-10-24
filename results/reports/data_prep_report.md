# Data preparation report

## Cases and graph
- Merger (M.) cases in export: 10,335
- Cases without any date (dropped from edges): 7
- Date source used: {'notification_date': 10075, 'initiation_date': 111, 'last_decision_date': 89, 'diw_notification_date': 53}
- Cases with 0 / 1 / 2+ parsed companies: 0 / 59 / 10,276
- Spacing/hyphen spelling variants merged: 85 names into 85 (e.g. ABN-AMRO -> ABN AMRO, AKZONOBEL -> AKZO NOBEL, ALIMENTATION COUCHE-TARD -> ALIMENTATION COUCHE TARD)
- Case-company edges: 25,486
- Distinct companies: 14,281
- Within-case company pairs (with repeats): 21,513

## DIW cross-check (1990-2014)
- diw_cases: 5,196
- diw_missing_from_ec: 0
- matched: 5,196
- ec_start_missing_filled_from_diw: 53
- date_exact: 4,814
- date_within_30d: 5,013
- date_off_gt_365d: 12
- ec_cases_1990_2014: 5,829
- ec_not_in_diw: 633

## Case outcomes (from EC decision types)
- Cases with a Phase 2 investigation: 308
- Cases with remedies: 514

| outcome                  |   1990-99 |   2000-09 |   2010-19 |   2020-26 |   total |
|:-------------------------|----------:|----------:|----------:|----------:|--------:|
| no_decision              |         2 |         1 |         1 |        22 |      26 |
| other                    |         6 |         8 |        16 |        14 |      44 |
| outside_scope            |        45 |         2 |         2 |         1 |      50 |
| phase1_cleared           |       975 |      2740 |      3029 |      2370 |    9114 |
| phase1_remedies          |        45 |       145 |       123 |        50 |     363 |
| phase2_cleared           |        11 |        34 |        16 |         4 |      65 |
| phase2_pending           |         0 |         0 |         0 |         2 |       2 |
| phase2_remedies          |        41 |        49 |        45 |        16 |     151 |
| prohibited               |        12 |         8 |        11 |         2 |      33 |
| referred_to_member_state |        10 |        71 |       119 |        72 |     272 |
| withdrawn                |        53 |        78 |        45 |        32 |     208 |
| total                    |      1200 |      3136 |      3407 |      2585 |   10328 |

### EC-derived outcome (rows) vs DIW outcome (columns), 1990-2014
Agreement: 98.1% of 5,196 cases (DIW codes Art. 6(1)(a) 'outside scope' cases as 'ph1 clear').

| outcome                  |   other |   ph1 clear |   ph1 rem |   ph1 withdrawal |   ph2 clear |   ph2 rem |   ph2 withdrawal |   prohibition |   referral to MS |
|:-------------------------|--------:|------------:|----------:|-----------------:|------------:|----------:|-----------------:|--------------:|-----------------:|
| other                    |      11 |           0 |         0 |                0 |           0 |         0 |                0 |             0 |                2 |
| outside_scope            |       0 |          39 |         1 |                0 |           0 |         0 |                0 |             0 |                0 |
| phase1_cleared           |       2 |        4635 |        16 |                0 |           0 |         1 |                0 |             0 |                4 |
| phase1_remedies          |       0 |           9 |       220 |                0 |           0 |         0 |                0 |             0 |                0 |
| phase2_cleared           |       1 |           0 |         0 |                0 |          45 |         5 |                0 |             0 |                0 |
| phase2_remedies          |       0 |           0 |         1 |                0 |           6 |        96 |                0 |             0 |                0 |
| prohibited               |       0 |           0 |         1 |                0 |           0 |         2 |                0 |            19 |                0 |
| referred_to_member_state |       0 |           6 |         0 |                0 |           0 |         0 |                0 |             0 |               62 |
| withdrawn                |       2 |           2 |         0 |                2 |           0 |         0 |                5 |             0 |                1 |

## Cases per year
|   year |   cases |   mean_companies |
|-------:|--------:|-----------------:|
|   1990 |   11.00 |             2.00 |
|   1991 |   64.00 |             2.08 |
|   1992 |   59.00 |             2.10 |
|   1993 |   59.00 |             2.25 |
|   1994 |   95.00 |             2.08 |
|   1995 |  110.00 |             2.06 |
|   1996 |  131.00 |             2.07 |
|   1997 |  169.00 |             2.24 |
|   1998 |  222.00 |             2.21 |
|   1999 |  280.00 |             2.17 |
|   2000 |  329.00 |             2.39 |
|   2001 |  337.00 |             2.31 |
|   2002 |  277.00 |             2.35 |
|   2003 |  212.00 |             2.35 |
|   2004 |  251.00 |             2.39 |
|   2005 |  331.00 |             2.30 |
|   2006 |  369.00 |             2.37 |
|   2007 |  405.00 |             2.28 |
|   2008 |  359.00 |             2.36 |
|   2009 |  266.00 |             2.48 |
|   2010 |  280.00 |             2.44 |
|   2011 |  319.00 |             2.53 |
|   2012 |  295.00 |             2.50 |
|   2013 |  284.00 |             2.54 |
|   2014 |  315.00 |             2.56 |
|   2015 |  342.00 |             2.44 |
|   2016 |  375.00 |             2.48 |
|   2017 |  388.00 |             2.58 |
|   2018 |  419.00 |             2.51 |
|   2019 |  390.00 |             2.63 |
|   2020 |  370.00 |             2.63 |
|   2021 |  417.00 |             2.67 |
|   2022 |  379.00 |             2.76 |
|   2023 |  366.00 |             2.74 |
|   2024 |  398.00 |             2.66 |
|   2025 |  390.00 |             2.63 |
|   2026 |  265.00 |             2.67 |

## Most frequent companies (check these for aliases)
| company       |   cases |
|:--------------|--------:|
| CVC           |     143 |
| KKR           |     134 |
| GOLDMAN SACHS |     108 |
| CARLYLE       |      97 |
| BLACKSTONE    |      92 |
| CINVEN        |      70 |
| MACQUARIE     |      70 |
| SIEMENS       |      68 |
| APOLLO        |      58 |
| ALLIANZ       |      57 |
| BAIN CAPITAL  |      54 |
| MITSUBISHI    |      50 |
| EDF           |      49 |
| MITSUI        |      49 |
| 3I            |      48 |
| ADVENT        |      47 |
| BROOKFIELD    |      46 |
| CPPIB         |      45 |
| TPG           |      44 |
| OTPP          |      44 |
