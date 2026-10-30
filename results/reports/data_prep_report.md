# Data preparation report

## Cases and graph
- Merger (M.) cases in export: 10,335
- Participant sources: {'caseCompanies': 6351, 'title_fallback': 3983, 'unavailable': 1}
- Prefer caseCompanies; use slash-separated titles only when company metadata is empty.
- Original structured names and source sector labels are retained for audit.
- Date: initiation_date; cases without one (dropped from edges): 149
- Cases with 0 / 1 / 2+ parsed companies: 1 / 53 / 10,281
- Spacing/hyphen spelling variants merged: 103 names into 103 (e.g. ABN-AMRO -> ABN AMRO, AKZONOBEL -> AKZO NOBEL, ALIMENTATION COUCHE-TARD -> ALIMENTATION COUCHE TARD)
- Case-company edges: 26,283
- Distinct companies: 14,915
- Within-case company pairs (with repeats): 24,746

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
|   1995 |  110.00 |             2.08 |
|   1996 |  131.00 |             2.11 |
|   1997 |  168.00 |             2.50 |
|   1998 |  222.00 |             2.29 |
|   1999 |  279.00 |             2.24 |
|   2000 |  330.00 |             2.45 |
|   2001 |  335.00 |             2.35 |
|   2002 |  278.00 |             2.53 |
|   2003 |  212.00 |             2.52 |
|   2004 |  245.00 |             2.45 |
|   2005 |  319.00 |             2.50 |
|   2006 |  354.00 |             2.73 |
|   2007 |  402.00 |             2.67 |
|   2008 |  350.00 |             2.68 |
|   2009 |  259.00 |             2.77 |
|   2010 |  273.00 |             2.71 |
|   2011 |  315.00 |             2.71 |
|   2012 |  281.00 |             2.73 |
|   2013 |  277.00 |             2.68 |
|   2014 |  301.00 |             2.76 |
|   2015 |  340.00 |             2.58 |
|   2016 |  391.00 |             2.53 |
|   2017 |  401.00 |             2.61 |
|   2018 |  411.00 |             2.54 |
|   2019 |  419.00 |             2.62 |
|   2020 |  351.00 |             2.65 |
|   2021 |  436.00 |             2.68 |
|   2022 |  359.00 |             2.76 |
|   2023 |  378.00 |             2.72 |
|   2024 |  392.00 |             2.64 |
|   2025 |  388.00 |             2.63 |
|   2026 |  191.00 |             2.75 |

## Most frequent companies (check these for aliases)
| company       |   cases |
|:--------------|--------:|
| CVC           |     146 |
| KKR           |     135 |
| GOLDMAN SACHS |     108 |
| CARLYLE       |      98 |
| BLACKSTONE    |      93 |
| CINVEN        |      69 |
| MACQUARIE     |      69 |
| SIEMENS       |      68 |
| ALLIANZ       |      58 |
| APOLLO        |      56 |
| BAIN CAPITAL  |      55 |
| MITSUBISHI    |      51 |
| EDF           |      49 |
| MITSUI        |      49 |
| 3I            |      47 |
| ADVENT        |      46 |
| BROOKFIELD    |      46 |
| CPPIB         |      46 |
| TPG           |      45 |
| OTPP          |      44 |
