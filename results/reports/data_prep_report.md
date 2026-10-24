# Data preparation report

## Cases and graph
- Merger (M.) cases in export: 10,335
- Date: initiation_date; cases without one (dropped from edges): 149
- Cases with 0 / 1 / 2+ parsed companies: 0 / 59 / 10,276
- Spacing/hyphen spelling variants merged: 85 names into 85 (e.g. ABN-AMRO -> ABN AMRO, AKZONOBEL -> AKZO NOBEL, ALIMENTATION COUCHE-TARD -> ALIMENTATION COUCHE TARD)
- Case-company edges: 25,143
- Distinct companies: 14,102
- Within-case company pairs (with repeats): 21,513

## Case outcomes (from EC decision types)
- Cases with a Phase 2 investigation: 308
- Cases with remedies: 514

| outcome                  |   1990-99 |   2000-09 |   2010-19 |   2020-26 |   total |
|:-------------------------|----------:|----------:|----------:|----------:|--------:|
| no_decision              |         2 |         1 |         1 |        22 |      26 |
| other                    |         6 |         2 |        11 |        14 |      33 |
| outside_scope            |        45 |         2 |         2 |         1 |      50 |
| phase1_cleared           |       975 |      2740 |      3103 |      2296 |    9114 |
| phase1_remedies          |        45 |       146 |       131 |        41 |     363 |
| phase2_cleared           |        11 |        34 |        16 |         4 |      65 |
| phase2_pending           |         0 |         0 |         0 |         2 |       2 |
| phase2_remedies          |        41 |        49 |        48 |        13 |     151 |
| prohibited               |        12 |         8 |        11 |         2 |      33 |
| referred_to_member_state |        10 |        25 |        38 |        71 |     144 |
| withdrawn                |        51 |        77 |        48 |        29 |     205 |
| total                    |      1198 |      3084 |      3409 |      2495 |   10186 |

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
|   1997 |  168.00 |             2.24 |
|   1998 |  222.00 |             2.19 |
|   1999 |  279.00 |             2.17 |
|   2000 |  330.00 |             2.39 |
|   2001 |  335.00 |             2.30 |
|   2002 |  278.00 |             2.35 |
|   2003 |  212.00 |             2.35 |
|   2004 |  245.00 |             2.38 |
|   2005 |  319.00 |             2.30 |
|   2006 |  354.00 |             2.37 |
|   2007 |  402.00 |             2.29 |
|   2008 |  350.00 |             2.36 |
|   2009 |  259.00 |             2.48 |
|   2010 |  273.00 |             2.43 |
|   2011 |  315.00 |             2.53 |
|   2012 |  281.00 |             2.50 |
|   2013 |  277.00 |             2.55 |
|   2014 |  301.00 |             2.56 |
|   2015 |  340.00 |             2.44 |
|   2016 |  391.00 |             2.47 |
|   2017 |  401.00 |             2.59 |
|   2018 |  411.00 |             2.54 |
|   2019 |  419.00 |             2.62 |
|   2020 |  351.00 |             2.65 |
|   2021 |  436.00 |             2.68 |
|   2022 |  359.00 |             2.77 |
|   2023 |  378.00 |             2.72 |
|   2024 |  392.00 |             2.64 |
|   2025 |  388.00 |             2.63 |
|   2026 |  191.00 |             2.75 |

## Most frequent companies (check these for aliases)
| company       |   cases |
|:--------------|--------:|
| CVC           |     142 |
| KKR           |     134 |
| GOLDMAN SACHS |     108 |
| CARLYLE       |      96 |
| BLACKSTONE    |      92 |
| CINVEN        |      69 |
| MACQUARIE     |      69 |
| SIEMENS       |      67 |
| ALLIANZ       |      57 |
| APOLLO        |      56 |
| BAIN CAPITAL  |      54 |
| MITSUBISHI    |      50 |
| EDF           |      49 |
| MITSUI        |      49 |
| 3I            |      47 |
| BROOKFIELD    |      46 |
| ADVENT        |      45 |
| CPPIB         |      45 |
| TPG           |      44 |
| OTPP          |      44 |
