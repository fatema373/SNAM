# Cleaning report

## Records
- Cases in: 10,335
- R1 dropped ancillary procedures (.AP): 17
- R2 dropped cases without a date: 7
- Cases out: 10,311

## Names (entity resolution)
- Distinct names before: 14,347; after merging (R4-R5): 14,208; after splitting placeholders (R7): 14,225
- R5 spelling variant: 91 changes
- R4 manual alias: 50 changes
- R7 generic placeholder: 34 changes
- R3 bracket artefact: 8 changes
- R3 manual: 1 changes
- R6 carve-out nodes flagged as 'asset': 428

## Network tables, before -> after
| table | before | after |
|---|---:|---:|
| case-company edges | 25,495 | 25,455 |
| companies | 14,364 | 14,225 |
| company pairs | 20,449 | 20,407 |
| pairs seen in 2+ cases | 838 | 850 |

## Merges that touch the most cases
| before                                | after                              | rule                |   cases |
|:--------------------------------------|:-----------------------------------|:--------------------|--------:|
| PARTNERS                              | PARTNERS GROUP                     | R4 manual alias     |      17 |
| INVESTOR                              | INVESTOR AB                        | R4 manual alias     |       5 |
| DU PONT                               | DUPONT                             | R5 spelling variant |       5 |
| SAINT-GOBAIN                          | SAINT GOBAIN                       | R5 spelling variant |       4 |
| WEST LB                               | WESTLB                             | R5 spelling variant |       3 |
| UNICREDITO                            | UNICREDIT                          | R4 manual alias     |       3 |
| DAIMLER CHRYSLER                      | DAIMLERCHRYSLER                    | R5 spelling variant |       3 |
| HEWLETT-PACKARD                       | HEWLETT PACKARD                    | R5 spelling variant |       3 |
| INGERSOLL-RAND                        | INGERSOLL RAND                     | R5 spelling variant |       2 |
| KNORR-BREMSE                          | KNORR BREMSE                       | R5 spelling variant |       2 |
| TELEDANMARK                           | TELE DANMARK                       | R5 spelling variant |       2 |
| CNP-ASSURANCES                        | CNP ASSURANCES                     | R5 spelling variant |       2 |
| SODEXHO                               | SODEXO                             | R4 manual alias     |       2 |
| VOLVO CAR                             | VOLVO CARS                         | R4 manual alias     |       2 |
| LA CAISSE DES DEPOTS ET CONSIGNATIONS | CAISSE DES DEPOTS ET CONSIGNATIONS | R4 manual alias     |       2 |
