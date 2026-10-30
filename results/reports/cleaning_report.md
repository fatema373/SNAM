# Cleaning report

## Records
- Cases in: 10,335
- R1 dropped ancillary procedures (.AP): 17
- R2 dropped cases without a date: 149
- Cases out: 10,169

## Names (entity resolution)
- Distinct names before: 14,099; after merging (R4-R5): 14,055; after splitting placeholders (R7): 14,072
- R4 manual alias: 42 changes
- R7 generic placeholder: 34 changes
- R5 spelling variant: 5 changes
- R3 manual: 1 changes
- R6 carve-out nodes flagged as 'asset': 420

## Network tables, before -> after
| table | before | after |
|---|---:|---:|
| case-company edges | 25,141 | 25,110 |
| companies | 14,100 | 14,072 |
| company pairs | 20,141 | 20,146 |
| pairs seen in 2+ cases | 836 | 826 |

## Merges that touch the most cases
| before                                | after                               | rule                |   cases |
|:--------------------------------------|:------------------------------------|:--------------------|--------:|
| PARTNERS                              | PARTNERS GROUP                      | R4 manual alias     |      17 |
| INVESTOR                              | INVESTOR AB                         | R4 manual alias     |       5 |
| AXA PE                                | AXA PRIVATE EQUITY                  | R4 manual alias     |       2 |
| MACQUAIRIE                            | MACQUARIE                           | R4 manual alias     |       2 |
| LA CAISSE DES DEPOTS ET CONSIGNATIONS | CAISSE DES DEPOTS ET CONSIGNATIONS  | R4 manual alias     |       2 |
| VOLVO CAR                             | VOLVO CARS                          | R4 manual alias     |       2 |
| VEOLIA ENVIRONMENT                    | VEOLIA ENVIRONNEMENT                | R4 manual alias     |       1 |
| OJSC POWER MACHINES                   | PJSC POWER MACHINES                 | R4 manual alias     |       1 |
| KLOECKNER                             | KLOCKNER                            | R4 manual alias     |       1 |
| SCHMOLZ & BICKENBACH                  | SCHMOLZ + BICKENBACH                | R5 spelling variant |       1 |
| KAMPPI SHOPPING CENTER                | KAMPPI SHOPPING CENTRE              | R4 manual alias     |       1 |
| STARWOOD HOTEL & RESORTS WORLDWIDE    | STARWOOD HOTELS & RESORTS WORLDWIDE | R4 manual alias     |       1 |
| DANSK SUPERMARKET                     | DANSK SUPERMARKED                   | R4 manual alias     |       1 |
| PARTNER IN PET FOODS                  | PARTNER IN PET FOOD                 | R4 manual alias     |       1 |
| FORMOSA I WIND POWER                  | FORMOSA 1 WIND POWER                | R4 manual alias     |       1 |
