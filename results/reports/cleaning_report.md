# Cleaning report

## Records
- Cases in: 10,335
- R1 dropped ancillary procedures (.AP): 17
- R2 dropped cases without a date: 7
- Cases out: 10,311

## Names (entity resolution)
- Distinct names before: 14,261; after merging (R4-R5): 14,208; after splitting placeholders (R7): 14,225
- R4 manual alias: 50 changes
- R7 generic placeholder: 34 changes
- R5 spelling variant: 5 changes
- R3 manual: 1 changes
- R6 carve-out nodes flagged as 'asset': 428

## Network tables, before -> after
| table | before | after |
|---|---:|---:|
| case-company edges | 25,486 | 25,455 |
| companies | 14,262 | 14,225 |
| company pairs | 20,404 | 20,407 |
| pairs seen in 2+ cases | 859 | 850 |

## Merges that touch the most cases
| before                                | after                              | rule                |   cases |
|:--------------------------------------|:-----------------------------------|:--------------------|--------:|
| PARTNERS                              | PARTNERS GROUP                     | R4 manual alias     |      17 |
| INVESTOR                              | INVESTOR AB                        | R4 manual alias     |       5 |
| UNICREDITO                            | UNICREDIT                          | R4 manual alias     |       3 |
| EQT NORTHERN EUROPE                   | EQT                                | R4 manual alias     |       2 |
| LA CAISSE DES DEPOTS ET CONSIGNATIONS | CAISSE DES DEPOTS ET CONSIGNATIONS | R4 manual alias     |       2 |
| MACQUAIRIE                            | MACQUARIE                          | R4 manual alias     |       2 |
| SODEXHO                               | SODEXO                             | R4 manual alias     |       2 |
| AXA PE                                | AXA PRIVATE EQUITY                 | R4 manual alias     |       2 |
| VOLVO CAR                             | VOLVO CARS                         | R4 manual alias     |       2 |
| JEFFERSON SMURFITT                    | JEFFERSON SMURFIT                  | R4 manual alias     |       1 |
| AMERIC HOME PRODUCTS                  | AMERICAN HOME PRODUCTS             | R4 manual alias     |       1 |
| CABLE + WIRELESS                      | CABLE & WIRELESS                   | R5 spelling variant |       1 |
| TPG PARTNERS                          | TPG                                | R4 manual alias     |       1 |
| VIAG INTERCOM                         | VIAG INTERKOM                      | R4 manual alias     |       1 |
| ELF AQUITAINE°                        | ELF AQUITAINE                      | R5 spelling variant |       1 |
