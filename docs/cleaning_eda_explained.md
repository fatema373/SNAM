# `cleaning_eda.ipynb` explained, section by section

This is a study guide for `notebooks/cleaning_eda.ipynb`. For every section it says **what** is done,
**why**, **how the code does it**, **what came out**, and **which lecture** it belongs to.
Open the notebook next to this file and follow along; section numbers match the notebook.

All numbers below are from the final, verified run (24/24 independent checks passed, and two separate runs
gave identical output).

---

## The big picture in one paragraph

We want to predict which companies will appear together in an EU merger case for the first time next year
(link prediction). Before predicting anything, we must make sure the **graph is right** (Lecture 4: *"make sure
you are using the right graph before doing the analysis"*). So the notebook:

1. **reads** the raw EC export and turns every case title into a clean list of companies (section 2),
2. **audits** the data for problems (section 3),
3. **cleans** it with eight rules R1–R8 (section 4), including the team decision to remove CVC and KKR,
4. **builds** the company network and **describes** it with the course measures (sections 5–14),
5. **checks** whether next-year link prediction is even feasible on this data (section 15),
6. **tests robustness:** would the results change if CVC and KKR were kept? (section 15.1).

```
raw EC JSON ──► parse titles ──► case table ──► audit ──► clean (R1–R8) ──► company network ──► measures ──► feasibility
                   (2.1)          (2.3)          (3)          (4)                (6)              (7–14)        (15)
```

---

## 1. Setup

**What:** imports, folder paths, a fixed random seed (`SEED = 42`) and one chart style for every figure.

**Why the seed matters:** several steps are random (sampled betweenness, sampled shortest paths, Louvain).
A fixed seed makes the results the same every time you run the notebook.

**Detail worth knowing:** `ROOT` is worked out so the notebook runs both from the project folder and from
`notebooks/`. Figures are saved to `results/figures/`, tables to `results/tables/`.

---

## 2. Preprocessing: from the raw files to a case table

### The input file

| File | What it is | Role |
|---|---|---|
| `data/raw/case-data-M.json` | EC Competition Case Search export, merger cases | **the only data source** |

### 2.1 Company names from the case title (`names.py` code)

**The problem:** there is no clean company list. The field `caseCompanies` is empty for 3,984 cases, so the
companies must be read from the title, e.g. `ABB / BILFINGER / MVV ENERGIE / JV`.

**The six steps (in this order):**

1. **Remove brackets from the whole title first** (`strip_parens`). Titles contain references like
   `(IV/35271)`. If we split on `/` first, the bracket is cut in half and `35271)` becomes a fake company.
   Removing brackets *before* splitting prevents that. Nested brackets are handled by removing the innermost
   `(...)` repeatedly.
2. **Split on `/` and normalise each part** (`normalise`): typographic quotes/dashes → plain ASCII
   (`SOTHEBY’S` = `SOTHEBY'S`), remove accents, uppercase, remove punctuation (`E.ON` → `EON`),
   join initials (`A P MOLLER` → `AP MOLLER`).
3. **Strip endings that don't identify the firm:** legal forms (`AG`, `LTD`, `GMBH`…), `GROUP`/`HOLDING`,
   `ET AL`, fund numbers (`EQT IV` → `EQT`), and a leading `THE`.
4. **Drop placeholders** that are not companies: `JV`, `NEWCO`, `TARGET`…
5. **Apply hand-made aliases** from `config/aliases.csv`: **spelling fixes only** (`DOW CHEMICALS` → `DOW CHEMICAL`).
   Blurry cases stay separate companies: manager entities (`APOLLO MANAGEMENT` vs `APOLLO`), full names
   (`PAI PARTNERS` vs `PAI`), fund vehicles and renamed firms.
6. **Merge spacing/hyphen variants** (`spelling_variants`) after all titles are parsed: names that are equal
   once spaces and hyphens are ignored get the most frequent spelling (`DU PONT` → `DUPONT`). 85 names merged.

**Rule kept on purpose:** parents and subsidiaries stay separate (`SIEMENS` ≠ `SIEMENS HEALTHINEERS`).

**Known limit (shown in the demo cell):** `Ø` and `Æ` are letters, not accents, so `MØLLER` and `MOLLER` stay
different unless an alias joins them.

### 2.2 Reading the EC export (`prepare_data.py` code)

For every case whose ID starts with `M.` (two non-merger `C.` records are skipped) the code keeps:

- **companies** (from 2.1),
- **the case date** = the **initiation date** (when the Commission opened the case file). Of the EC's dates it has the
  fewest missing values (149, against 260 for the notification date); cases without one are dropped in cleaning (R2),
- **sectors** (NACE codes like `G.46`),
- **outcome**: a case can have several decisions; `classify_outcome` takes the *most final* one in the order
  prohibition > Phase 2 with remedies > Phase 2 clearance > Phase 1 with remedies > Phase 1 clearance > referral > withdrawal.
  `outcome_date` is when it was decided. **Leakage rule:** if outcomes are ever used as features, only cases
  decided before the cutoff may be used.

### 2.3 Building the case table

`load_cases` turns the JSON into one row per case; `build_edges` turns that into one row per company in a case
(the **bipartite edge list**).

| Result | Value |
|---|---|
| merger cases | 10,335 |
| cases without an initiation date | 149 |
| cases with 1 / 2+ companies | 59 / 10,276 |
| case-company rows | 25,143 |
| distinct companies | 14,102 |

### 2.4 Save

Writes `cases.parquet` and `case_company_edges.parquet` (the same files `src/prepare_data.py` writes).

---

## 3. Data audit (Lecture 4: graph identification)

Lecture 4: real network data is *noisy, incomplete and at the wrong level of abstraction*. The audit looks for
problems in the **records** (cases) and in the **names** (nodes).

### 3.1 Missing values

- `initiation_date` (the case date) is missing for 149 cases; they cannot be placed in a year and R2 drops them.
  `notification_date` is missing more often (260 cases) and is not used.
- `simplified` missing for 52% of cases: filled for early cases, empty for recent ones (78% missing in 2015–2019,
  all of 2020–2026). Used only for description.
- `sectors` empty for 148 cases: sectors are a node *attribute*, never a node, so the graph is not affected.

### 3.2 Which date: initiation or notification?

The initiation date exists for every case that has a notification date, plus 94 more, so it has the fewest gaps. It is
often *earlier* than the notification (the Commission opens the file during pre-notification contacts): of 10,075 cases with
both, 3,868 have an earlier initiation date (median 52 days), and 778 fall in a different year. Every case uses the
initiation date, so all cases are dated the same way.

### 3.3 Records that are not merger notifications

17 IDs look like `M.10493.AP`. They are **ancillary procedures** (fines for gun-jumping, interim measures, Article 21
procedures) about a merger that already has its own case; `ILLUMINA / GRAIL` appears four extra times in 2021–2022.
Keeping them would make an old pair look "new again" in a later year. **Rule R1 drops them.**

### 3.4 Name problems

| Problem | Example | Lecture 4 term | Effect |
|---|---|---|---|
| same company, different spelling | `BERTELSMAN` / `BERTELSMANN` | entity resolution (duplicates) | one firm split into 2 nodes |
| bracket leftovers | `35271)` | noisy data | fake nodes (now prevented in 2.1) |
| one name, many objects | `HOTEL PORTFOLIO` in 4 unrelated deals | one reference, several entities | false links |
| over-stripped names | `PARTNERS` (really Partners Group) | normalisation error | unreadable name |

**Fuzzy matching:** every name is compared with every other with an edit-distance similarity (`rapidfuzz`, threshold 92%).
It finds 132 candidate pairs, but some are **different companies** (`DEUTSCHE BAHN`/`DEUTSCHE BANK`,
`JUNIPER`/`UNIPER`). This is Lecture 4's *feature-based similarity + threshold* method, and it shows the weakness
the lecture warns about: a string threshold cannot tell a typo from a different entity. So only **verified** pairs
are merged (rule R4).

The notebook writes all candidates to `results/tables/alias_candidates_review.csv` with evidence for each pair (case counts,
years, example titles, sectors, shared partners, Levenshtein distance, and whether R4/R5 already merge it). Fill the
`same_company` column with yes/no and add confirmed spelling variants to `config/cleaning_aliases.csv`.

---

## 4. Cleaning: rules R1–R8 (`clean_data.py` code)

| Rule | What it does | Why | Changes |
|---|---|---|---|
| **R1** | drop the 17 `.AP` records | not new notifications | 17 cases |
| **R2** | drop the 149 cases without an initiation date | can't be placed in a year | 149 cases |
| **R3** | repair bracket leftovers; restore `ALBACOM (BT / BNL)` to 3 companies | parsing noise | 1 (the rest is already fixed by 2.1) |
| **R4** | 43 verified manual aliases (`config/cleaning_aliases.csv`), **spelling only** | typos (`BERTELSMAN`), transliterations (`KLOECKNER` = `KLOCKNER`), plural/singular, punctuation (`BILFINGER+BERGER`); renamed firms and fund vehicles stay separate | 43 |
| **R5** | merge names equal after ignoring spaces, hyphens, dots, apostrophes, `+`/`&` | `CABLE + WIRELESS` = `CABLE & WIRELESS` | 5 |
| **R6** | flag carve-outs (`CERTAIN ASSETS OF PFIZER`) as `node_type = "asset"` | real participants, but can never return in a later case | 420 flagged, not dropped |
| **R7** | give generic placeholders one node per case (`HOTEL PORTFOLIO [M.7705]`) | one shared node would falsely link unrelated deals | 34 |
| **R8** | remove CVC and KKR (`REMOVE_CVC_KKR = True`): a name that is only `CVC`/`KKR` leaves every case, the word is deleted from other names (`CVC CAPITAL PARTNERS` → `CAPITAL PARTNERS`, `PERMIRA-KKR` → `PERMIRA`, `CVC DIF` → `DIF`) | team decision | 10 names |

**How R4 + R5 work in code (`build_name_map`):** first the manual aliases, then group names by a "squashed" key
(R5) and give every group its most frequent spelling. Grouping by a key is **transitive by construction**, which
avoids Lecture 4's pairwise-matching problem (a ≈ b and b ≈ c but a ≠ c).

**`build_tables`** then makes the three network tables:

- `links`: one row per company in a case,
- `pairs`: one row per company pair, with `weight` (shared cases), `newman_weight`, `first_year`, `case_ids`,
- `nodes`: one row per company, with `n_cases`, first/last year, `degree`, `node_type`.

**Before → after cleaning**

| | before | after |
|---|---:|---:|
| cases | 10,335 | 10,169 |
| case-company links | 25,143 | 24,837 |
| companies | 14,102 | 14,067 |
| company pairs | 20,145 | 19,752 |

**Why do links and pairs go down?** Removing CVC and KKR (R8) takes out 275 case-company links and all their pairs;
137 cases are left with a single company. The other 31 removed links belong to the `.AP` cases (minus the 2 restored for
Albacom). Splitting placeholders (R7) and restoring BT/BNL add a few pairs; merges only join duplicate pairs.

**Did the hubs change?** Bertelsmann, Macquarie and Merrill Lynch gained partners hidden under a typo (R4);
DuPont and ThyssenKrupp were already merged in 2.1.

---

## 5. Exploring the cases

### 5.1 Cases per year
Activity rises through the 1990s (the regulation started in September 1990, so 1990 has only 11 cases), dips after
the dot-com crash (2002–03: 277 and 212) and the financial crisis (2009: 266), and stays at about 340–420 a year
from 2015. **2026 is partial** and is excluded from comparisons of complete years.

### 5.2 Case size
A case with *n* companies creates *n(n−1)/2* pairs, a fully connected group (**clique**).

| companies in case | share of cases | share of pairs created |
|---|---:|---:|
| 2 | 62% | 30% |
| 3 | 29% | 41% |
| 4 or more | 8% | 29% |

**Why it matters:** cliques are full of triangles, so large cases inflate clustering (see section 8). Newman
weights (section 6) reduce large cases' weight in link *strength*, but clustering is unweighted and keeps the effect.

### 5.3 Outcomes
88.4% of cases are cleared in Phase 1 without conditions; only 33 were prohibited. Outcomes are case attributes,
**not** the prediction target.

### 5.4 Sectors
The most common NACE sections are C manufacturing (5,342 cases), G trade, J information & communication,
K finance, H transport, D energy. A case can have several sectors.

---

## 6. From the bipartite graph to the company network (Lecture 1)

This is the core modelling decision. The data is **bipartite** (cases ↔ companies), an *affiliation network*
in Lecture 1's terms. The **projection** (Lecture 1: *folded/projected bipartite graph*) removes the cases:
**two companies are linked if they appear in the same case.**

Each link carries:
- `weight` = number of shared cases (like co-authored papers in Assignment 1; strongest: PSPIB–SEGRO, 22),
- `newman_weight` = Σ 1/(n_c − 1) over shared cases: a 2-company case gives 1, a 7-company case only 1/6,
  so large consortia don't dominate (Newman's collaboration weighting).

**Result:** 14,067 companies, 19,752 links, mean degree 2.81, density 0.000200 (very sparse).

**Nice property:** a company's Newman strength equals its number of cases (counting only cases where it has at least
one partner). So Newman weighting turns "how many partners" back into "how many deals". Goldman Sachs stays
on top under both weightings; Macquarie drops from 3rd to 4th because many of its deals are big consortia.

**What a link does *not* mean:** that the two companies dealt with each other. A 5-company consortium links all 5.

---

## 7. Degree distribution (Lecture 2)

Degree *k* = number of distinct partners; P(k) = share of companies with degree *k*.

**Result:** median 2, mean 2.81, maximum 180 (Goldman Sachs); 37% have exactly one partner. On a log-log plot the points fall
roughly on a straight line up to k ≈ 200: a **heavy-tailed (power-law-like)** distribution, as for MSN in Lecture 2.
Most companies appear in one deal; a few private-equity houses have 180–200 partners. The mean says little about a
typical company.

---

## 8. Clustering coefficient (Lecture 2, Lecture 3)

Cᵢ = 2eᵢ / (kᵢ(kᵢ−1)) = share of a company's partner pairs that are themselves linked. C(k) = average over companies
with degree *k*.

**Result:** average clustering **0.449**, transitivity (global clustering) **0.105**. C(k) **falls with degree**
(from 0.88 for degree 2 to 0.025 for the biggest hubs): small companies sit inside one deal (a clique, C = 1); hubs
connect many deals whose members don't know each other. Transitivity is lower because most connected triples sit
around hubs and rarely close.

**The key caution:** much of this clustering is **mechanical**. Every case with 3+ companies is a full triangle by
construction. Lecture 3 explains high clustering by *triadic closure* (two companies with a common partner tend to
link); here it comes mostly from case cliques. This matters for section 15.

---

## 9. Shortest paths and the small world (Lecture 2)

All-pairs shortest paths are too slow for ~10,000 companies, so BFS runs from 500 random companies in the giant
component (a very accurate estimate).

**Result:** average path **6.21 hops**, 90% of pairs within 9, longest seen 21. Close to MSN's 6.6 in Lecture 2,
even though most companies have only 2 partners: private-equity hubs act as **shortcuts**. Short paths + high
clustering = the two marks of a **small world**. The long tail (22 hops) shows groups hanging off the core through
long chains (*edge locality*).

---

## 10. Connected components (Lecture 1, Lecture 2)

**Result:** 1,659 components. The **giant component** holds 9,673 companies (**68.8%**); the second largest has only
19; 888 components are a single 2-company deal between firms that never appear again.

**Why it matters for prediction:** two companies in different components have **no path**, so path-based methods
cannot score them.

---

## 11. Betweenness centrality (Lecture 3)

Betweenness of v = share of shortest paths between other companies that pass through v (estimated from 500 sampled
sources).

**Result:** **82%** of companies have betweenness 0 (leaves, inside one clique, or in small components). A handful of
firms carry most paths: Goldman Sachs (0.064), Blackstone (0.050), Macquarie (0.040), Siemens, Carlyle, Allianz,
Siemens, CPPIB, 3i. These are Lecture 3's **brokers / gatekeepers** that connect otherwise separate groups; they are
also the highest-degree companies.

---

## 12. Concentration of participation

**Result:** 77.4% of companies appear in only one case; the top 1% (140 companies) hold 15.1% of all participations;
Gini = 0.39. The Gini looks moderate only because almost everyone sits at the minimum of one case: the inequality is in
the tail. Carve-out *asset* nodes (R6) appear in one case in 97% of instances, as expected.

---

## 13. How the network grows over time

The cumulative network at the end of each year (everything observed so far).

| year | companies | links | mean degree | giant share | newcomers that year |
|---|---:|---:|---:|---:|---:|
| 1995 | 665 | 488 | 1.47 | 3% | 79% |
| 2005 | 4,109 | 4,454 | 2.17 | 49% | 64% |
| 2015 | 8,498 | 10,441 | 2.46 | 62% | 63% |
| 2025 | 13,828 | 19,281 | 2.79 | 68% | 58% |

**Result:** the network keeps getting more connected (the mean degree rises: *densification*), yet in **every year
most companies are newcomers** (at least 58% in complete years, 54% in the partial year 2026). This is the data-side reason why only a small share of future links
can be predicted from history (section 15).

---

## 14. Communities, assortativity, five-year windows, GraphML (`build_network.py` code, Lecture 3)

- **Bipartite graph:** 10,169 case nodes, 14,067 company nodes, 24,837 edges; the largest component holds 72.6% of all nodes.
- **Links shared in 2+ cases:** 799 (maximum 22, PSPIB–SEGRO).
- **Degree assortativity −0.028:** essentially neutral; big firms don't especially link to big firms.
- **Diameter of the giant component:** at least 22 (an approximation that gives a lower bound).

**Communities (Lecture 3, modularity).** Louvain on the giant component finds **66 communities, modularity Q = 0.847** (68 and 0.848 in the scripts, see the note below).
Lecture 3 defines modularity as actual minus expected links inside groups and calls 0.3 < Q < 0.7 a significant
community structure; ours is higher, partly because every case is a clique that stays inside one community.
Louvain is not in the lecture: it is a fast greedy method that maximises the **same Q** as the lecture's methods.
Most large communities form around investors (Blackstone/CPPIB/CDPQ/GIP, Macquarie/OTPP/APG/BCI, Carlyle/Advent/PAI,
TPG/TA Associates/Oaktree, Goldman Sachs/Deutsche Bank/Cerberus, Bain Capital/EQT/BC Partners), plus sector clusters:
utilities & insurers (CDC/EDF/Engie/AXA), energy (BP/ENI/Total/Mubadala) and chemicals & trading (Mitsui/DuPont/Dow).

> **Reproducibility note:** Louvain iterates over sets of names, and Python changes string hashes in every run, so a
> seed alone is not enough. The notebook runs Louvain on integer labels with names sorted. The count still depends on
> the networkx version: 66 with networkx 3.2 (the notebook), 68 with networkx 3.7 (the project environment used by
> `src/build_network.py`). Modularity is 0.85 in both, so the two partitions are equally good.

**Five-year windows:** only the cases inside each window. A window's giant component holds under a third of its
companies in most windows (40% at most, in 2020–2024), because firms rarely meet twice within five years. 2020–2024 has
the highest clustering (larger consortia).

**Outputs:** a node table with betweenness, component and community, and `data/processed/company_network_clean.graphml`
for Gephi.

**14.1 Drawing the core.** All 14,000 companies would be a hairball, so the notebook draws the *core*: the 298 companies
with at least 8 cases and the 731 links among them, coloured by communities found within the core, sized by partners.
It is saved as `results/figures/network_core.png`. Private-equity houses and banks form the dense centre; industrial
groups (Siemens, Mitsubishi, Mitsui) sit around it.

**14.2 How communities and hubs evolved (RQ1).** The proposal's RQ1 asks how the network evolved, with Louvain on the
cumulative and five-year snapshots. So every snapshot gets its own Louvain partition (`results/tables/network_snapshots.csv`),
the five biggest hubs of each window are listed (`hubs_by_window.csv`), and community **stability** is measured with the
normalised mutual information (NMI) of two partitions on the companies they share (1 = same groups, 0 = unrelated;
`community_stability.csv`). Chart: `results/figures/evolution.png`.

| Window | Biggest hub | Hubs 2–3 |
|---|---|---|
| 1990–1994 | Mannesmann | Philips, Elf |
| 1995–1999 | BT | Siemens, Bertelsmann |
| 2000–2004 | Siemens | Goldman Sachs, 3i |
| 2005–2009 | Goldman Sachs | Deutsche Bank, 3i |
| 2010–2014 | Mitsubishi | Goldman Sachs, Carlyle |
| 2015–2019 | CPPIB | Engie, Macquarie |
| 2020–2024 | Macquarie | Blackstone, OTPP |

- **Hubs shifted from industry to finance:** industrial groups in the 1990s, banks and early private equity in the 2000s,
  and since 2015 almost only financial investors (pension funds, infrastructure investors, private equity).
- **Modularity rose, then fell:** about 0.91 in 2003–2006 while the giant component formed, then down to 0.85 in 2026
  (windows stay between about 0.83 and 0.89). Groups stay strong but are increasingly joined together.
- **Communities reorganise more over time:** NMI between cumulative partitions five years apart falls from about 0.86
  (2000→2005) to about 0.73 (2020→2025).

---

## 15. Feasibility of next-year link prediction (`feasibility.py` code, Lecture 4)

This is exactly Lecture 4's **link-prediction problem**: from the network up to time *t*, predict the edges added by *t′*.
Here: at the end of year Y, predict which pairs appear together **for the first time** in Y+1.

**Definitions**

- **positive** = a new pair in Y+1 whose two companies were both seen by Y (only these can be predicted from history),
- **coverage** = positives / all new pairs,
- **candidates** = pairs of seen companies never linked before; **base rate** = positives / candidates.

**Results (2015–2025 pooled unless stated)**

| Measure | Value | What it means |
|---|---|---|
| coverage | **15.4%** | 85% of new pairs involve a newcomer: no history-based method can predict them |
| positives in 2025 | **150** among **88.8 million** candidates | base rate ≈ 1.7 × 10⁻⁶: a needle in a haystack |
| positives with a common neighbour | **12.1%** | common neighbours, Jaccard and Adamic–Adar give 0 for most positives |
| positives in the same component | **73%** | path-based scores can reach most of them |
| positives involving a hub (≥ 10 prior cases) | **50%** | preferential attachment (degree) is promising |

**How to evaluate** (Lecture 4): rank all candidate pairs, take the top |E_new| (150 in 2025), count how many are
correct; also AUC-PR and Hits@k, with sampled negatives for training.

**The key insight for the report:** Lecture 4 motivates common-neighbour scores by high clustering (triadic closure).
Our clustering is high, but mostly *inside* cases (section 8), so it helps little for *new* pairs.

**15.1 Robustness check: with CVC and KKR kept (`robustness.py` code).** The team removed CVC and KKR, two of the biggest
hubs (R8). To show the conclusions do not depend on that decision, the cleaning is rerun with R8 off and the key numbers are
compared (`results/tables/robustness_cvc_kkr.csv`):

| | without CVC and KKR (main) | with CVC and KKR |
|---|---:|---:|
| companies / links | 14,067 / 19,752 | 14,073 / 20,150 |
| max degree | 180 (Goldman Sachs) | 202 (KKR) |
| average clustering / transitivity | 0.449 / 0.105 | 0.458 / 0.092 |
| giant component share | 68.8% | 70.3% |
| average shortest path | 6.21 | 6.24 |
| modularity | 0.848 | 0.842 |
| top brokers | Goldman Sachs, Blackstone, Macquarie | KKR, Goldman Sachs, CVC |
| coverage of new pairs 2015–2025 | 15.4% | 15.7% |
| positives in 2025 | 150 | 157 |
| positives sharing a neighbour / same component / with a hub | 12.1% / 72.7% / 50.4% | 13.7% / 74.5% / 52.5% |

**Same conclusions either way.** Removing the two hubs makes the network slightly less connected and slightly harder to
predict. It left 137 cases with one company (almost all "CVC / target" or "KKR / target" buyouts; listed in
`results/tables/r8_single_company_cases.csv`).

---

## 16. Summary of findings

| Finding | Number |
|---|---|
| cases after cleaning | 10,169 |
| companies / links | 14,067 / 19,752 |
| mean / median / max degree | 2.81 / 2 / 180 |
| average clustering / transitivity | 0.449 / 0.105 |
| average shortest path (giant component) | 6.21 |
| giant component share | 68.8% |
| communities / modularity | 66 / 0.847 (scripts: 68 / 0.848) |
| coverage of next-year new pairs | 15.4% |

In one sentence: **a sparse, heavy-tailed small world of small deal-cliques held together by a few private-equity hubs,
where most future links involve companies never seen before.**

---

## Glossary

| Term | Meaning |
|---|---|
| bipartite graph | two node types (cases, companies); links only between types |
| projection | the one-type network obtained by linking companies that share a case |
| degree | number of distinct partners |
| clustering coefficient | share of a node's partner pairs that are linked |
| transitivity | global clustering: closed triangles / connected triples |
| giant component | the largest connected group of nodes |
| betweenness | share of shortest paths passing through a node |
| modularity Q | links inside communities minus the number expected by chance |
| Louvain | fast greedy algorithm that maximises modularity |
| Newman weight | Σ 1/(n−1) over shared cases; down-weights large cases |
| entity resolution | deciding which records refer to the same real entity |
| coverage | share of new pairs that are predictable from history |
| base rate | positives / candidate pairs |

---

## Questions you may be asked (and the answers)

1. **Why remove brackets before splitting the title?** A `/` inside a bracket (`(IV/35271)`) would cut it in half and
   create a fake company `35271)`.
2. **Why merge `DU PONT`/`DUPONT` automatically but not `DEUTSCHE BAHN`/`DEUTSCHE BANK`?** The first pair is identical
   once spaces are ignored (exact key match, transitive and safe); the second is only *similar*, and they are different
   companies. Similarity + threshold alone creates errors (Lecture 4), so only verified pairs are merged by hand.
3. **Why drop `.AP` records?** They are follow-up procedures on an existing merger, not new deals; keeping them would
   make old pairs look new in a later year.
4. **Why one `HOTEL PORTFOLIO` node per case?** The same generic name stands for different objects; one shared node
   would link unrelated deals.
5. **Why does the number of pairs go up after cleaning?** R7 and the Albacom fix create new pairs; merges only join
   duplicate pairs.
6. **Is the high clustering a social effect?** Mostly not: every case with 3+ companies is a clique by construction.
7. **Why is modularity above Lecture 3's 0.3–0.7 range?** Partly the same mechanical effect: each case is a clique
   inside one community.
8. **Why can't we predict most future links?** 85% of new pairs involve a company never seen before (newcomers are the
   majority in every complete year).
9. **Which baseline should work best?** Preferential attachment and path-based scores: 50% of positives involve a hub
   and 73% are in the same component, while only 12.1% share a neighbour.
10. **Why 66 communities in the notebook but 68 in the report?** Different networkx versions (3.2 vs 3.7); modularity
    0.85 in both, equally good.
11. **Why are `APOLLO` and `APOLLO MANAGEMENT` separate nodes?** Aliases are spelling fixes only; whenever it is unclear
    whether two names are the same company (manager entities, fund vehicles, renamed firms), they stay separate.
12. **Where are CVC and KKR?** The team decided to remove them (rule R8): the names `CVC` and `KKR` leave every case, and
    the word is deleted from other names. Keeping them gives the same conclusions (section 15.1).
13. **How did the network evolve (RQ1)?** It grew from a few hundred to 14,000 companies and the giant component from 3%
    to 68%; the hubs shifted from industrial groups to financial investors; modularity peaked around 2004 and has fallen
    since; communities persist but reorganise more over time (section 14.2).

---

## Known limitations

- `Ø`/`Æ` are not normalised (`MØLLER` ≠ `MOLLER`).
- Parents and subsidiaries are separate nodes by design; some analyses might want them merged.
- A link means "named in the same case", not "did a deal with each other".
- Only 43 manual aliases (R4); more typos certainly remain among the 133 fuzzy candidates and beyond.
- Aliases are spelling-only, so one firm can appear under several legal names (`APOLLO`, `APOLLO MANAGEMENT`); this
  splits some private-equity hubs (Apollo 58 + 28 + 6 cases, PAI 23 + 37) by design.
- 2026 is a partial year.
- Lecture 2 is cited for the degree, clustering and small-world material, but its slides are not in `lectures/`.
