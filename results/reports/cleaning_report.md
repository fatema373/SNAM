# Cleaning report

## Records
- Cases in: 10,335
- R1 dropped ancillary procedures (.AP): 17
- R2 dropped cases without a date: 149
- Cases out: 10,169

## Names (entity resolution)
- Distinct names before: 14,101; after merging (R4-R5): 14,056; after splitting placeholders (R7): 14,067
- R4 manual alias: 43 changes
- R7 generic placeholder: 34 changes
- R8 CVC/KKR removed: 10 changes
- R5 spelling variant: 5 changes
- R3 manual: 1 changes
- R6 carve-out nodes flagged as 'asset': 420

## Network tables, before -> after
| table | before | after |
|---|---:|---:|
| case-company edges | 25,143 | 24,837 |
| companies | 14,102 | 14,067 |
| company pairs | 20,145 | 19,752 |
| pairs seen in 2+ cases | 836 | 799 |

## Merges that touch the most cases
| before                                | after                              | rule                |   cases |
|:--------------------------------------|:-----------------------------------|:--------------------|--------:|
| PARTNERS                              | PARTNERS GROUP                     | R4 manual alias     |      17 |
| INVESTOR                              | INVESTOR AB                        | R4 manual alias     |       5 |
| MACQUAIRIE                            | MACQUARIE                          | R4 manual alias     |       2 |
| LA CAISSE DES DEPOTS ET CONSIGNATIONS | CAISSE DES DEPOTS ET CONSIGNATIONS | R4 manual alias     |       2 |
| AXA PE                                | AXA PRIVATE EQUITY                 | R4 manual alias     |       2 |
| VOLVO CAR                             | VOLVO CARS                         | R4 manual alias     |       2 |
| VALOUREC                              | VALLOUREC                          | R4 manual alias     |       1 |
| DANSK SUPERMARKET                     | DANSK SUPERMARKED                  | R4 manual alias     |       1 |
| ELF AQUITAINE°                        | ELF AQUITAINE                      | R5 spelling variant |       1 |
| KOHLBERG KRAVIS & ROBERTS             | KOHLBERG KRAVIS ROBERTS            | R4 manual alias     |       1 |
| BANCO COMMERCIAL PORTUGUES            | BANCO COMERCIAL PORTUGUES          | R4 manual alias     |       1 |
| ZUERICH                               | ZURICH                             | R4 manual alias     |       1 |
| AMERIC HOME PRODUCTS                  | AMERICAN HOME PRODUCTS             | R4 manual alias     |       1 |
| CABLE + WIRELESS                      | CABLE & WIRELESS                   | R5 spelling variant |       1 |
| MERILL LYNCH                          | MERRILL LYNCH                      | R4 manual alias     |       1 |
