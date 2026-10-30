# Cleaning report

## Records
- Cases in: 10,335
- R1 dropped ancillary procedures (.AP): 17
- R2 dropped cases without a date: 149
- Cases out: 10,169
- Cases with 0 / 1 / 2+ participants after cleaning: 0 / 195 / 9974
- CVC/KKR exclusion uses whole canonical names in config/excluded_participants.csv.
- Cases and unrelated compound participant labels are retained; no substring deletion.

## Names (entity resolution)
- Distinct names before: 14,914; after merging (R4-R5): 14,864; after splitting placeholders (R7): 14,878
- R8 resolved CVC/KKR exclusion: 297 changes
- R4 manual alias: 42 changes
- R7 generic placeholder: 38 changes
- R5 spelling variant: 11 changes
- R6 carve-out nodes flagged as 'asset': 448

## Network tables, before -> after
| table | before | after |
|---|---:|---:|
| case-company edges | 26,283 | 25,944 |
| companies | 14,915 | 14,878 |
| company pairs | 23,296 | 22,835 |
| pairs seen in 2+ cases | 893 | 849 |

## Merges that touch the most cases
| before                                | after                               | rule                |   cases |
|:--------------------------------------|:------------------------------------|:--------------------|--------:|
| PARTNERS                              | PARTNERS GROUP                      | R4 manual alias     |      17 |
| INVESTOR                              | INVESTOR AB                         | R4 manual alias     |       5 |
| LA CAISSE DES DEPOTS ET CONSIGNATIONS | CAISSE DES DEPOTS ET CONSIGNATIONS  | R4 manual alias     |       2 |
| MACQUAIRIE                            | MACQUARIE                           | R4 manual alias     |       2 |
| VEOLIA ENVIRONMENT                    | VEOLIA ENVIRONNEMENT                | R4 manual alias     |       2 |
| LEHMANN BROTHERS                      | LEHMAN BROTHERS                     | R4 manual alias     |       2 |
| AXA PE                                | AXA PRIVATE EQUITY                  | R4 manual alias     |       2 |
| VOLVO CAR                             | VOLVO CARS                          | R4 manual alias     |       2 |
| STARWOOD HOTEL & RESORTS WORLDWIDE    | STARWOOD HOTELS & RESORTS WORLDWIDE | R4 manual alias     |       1 |
| RUETGERS                              | RUTGERS                             | R4 manual alias     |       1 |
| LANDIS+GYR                            | LANDIS & GYR                        | R5 spelling variant |       1 |
| OJSC POWER MACHINES                   | PJSC POWER MACHINES                 | R4 manual alias     |       1 |
| KLOECKNER                             | KLOCKNER                            | R4 manual alias     |       1 |
| SCHMOLZ & BICKENBACH                  | SCHMOLZ + BICKENBACH                | R5 spelling variant |       1 |
| KAMPPI SHOPPING CENTER                | KAMPPI SHOPPING CENTRE              | R4 manual alias     |       1 |
