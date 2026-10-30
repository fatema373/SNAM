# Company names versus legal forms: CVC/KKR check

Checked 26 October 2026 using primary sources. These findings do not authorize a new entity-merging policy.

| Label | Evidence and interpretation | Parsing implication |
|---|---|---|
| A/S | Danish Business Authority identifies A/S as the abbreviation for aktieselskab, a company legal form. | Protect its internal slash before splitting participants, then strip the legal suffix under the existing normalization policy. |
| CVC Capital Partners | CVC's prospectus gives CVC Capital Partners plc as its company name and CVC as its commercial name. The Commission's M.1349 decision uses CVC Capital Partners / Dynoplast as the case title and identifies a specific CVC acquisition vehicle. | Preserve the name. CAPITAL PARTNERS alone is not a faithful replacement. This does not prove every CVC-labeled participant is the same legal entity across time. |
| KKR | KKR describes itself as a global investment firm. The Commission's M.3961 notice identifies Kohlberg Kravis Roberts & Co. L.P. (KKR). | KKR is an organization label, not a removable legal suffix. |
| PERMIRA-KKR | The official M.3961 notification describes PKS Media, jointly controlled by Permira and KKR. | This compound title label represents joint controllers in this case. Deleting KKR is not valid name normalization. Splitting compound labels requires a separate, source-backed participant policy. |
| Accel-KKR | Accel-KKR has its own corporate website and identifies itself as a software-focused investment firm. | Do not truncate this established name to ACCEL solely because KKR appears in it. |
| CVC DIF | CVC's 2023 acquisition announcement says DIF would retain operational and investment independence; the current CVC DIF site identifies the infrastructure strategy. | Treat any mapping across DIF/CVC DIF as a dated identity/aggregation decision, rather than deletion of a word. |

## Primary sources

- Danish Business Authority, section 4.1: https://erhvervsstyrelsen.dk/vejledning-stiftelse-af-aps-og-as
- CVC prospectus (22 April 2024), issuer information: https://www.cvc.com/media/bpgbpbai/cvc-capital-partners-plc-prospectus-22-april-2024.pdf
- Commission decision M.1349: https://ec.europa.eu/competition/mergers/cases/decisions/m1349_en.pdf
- Official Journal notice M.3961 (C 224/2): https://eur-lex.europa.eu/legal-content/EN/TXT/PDF/?uri=OJ%3AC%3A2005%3A224%3AFULL
- KKR: https://www.kkr.com/about
- Accel-KKR: https://www.accel-kkr.com/
- CVC/DIF acquisition announcement (5 September 2023): https://www.cvc.com/media/news/2023/2023-09-05-cvc-acquires-leading-infrastructure-manager-dif/
- CVC DIF: https://www.cvcdif.com/

## Recommended handling

Preserve these participant labels in the principal graph. If a research question calls for excluding particular investment firms, use an explicit resolved-entity exclusion in a separately named sensitivity analysis. Never remove a substring from another participant's label as an exclusion mechanism. Do not automatically merge every fund or subsidiary into a parent without an agreed node-identity policy.
