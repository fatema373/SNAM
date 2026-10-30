"""Company parsing and normalisation for structured metadata and merger titles.

Case titles look like "ABB / BILFINGER / MVV ENERGIE / JV". We split on "/",
normalise each part and drop placeholders that do not name a company.
"""

import csv
import re
import unicodedata
from pathlib import Path

# Parts that describe the transaction rather than a company.
PLACEHOLDERS = {
    "JV", "JOINT VENTURE", "NEWCO", "TARGET", "TARGETS", "TARGET ASSETS",
    "TARGET COMPANIES", "TARGET COMPANY", "TARGET BUSINESS", "JV DISSOLUTION",
    "ASSETS", "BUSINESS",
}

# Legal-form suffixes stripped from the end of a name (repeatedly).
LEGAL_SUFFIXES = {
    "AG", "SA", "SAS", "SPA", "SRL", "GMBH", "KG", "KGAA", "LTD", "LIMITED",
    "PLC", "INC", "CORP", "CORPORATION", "LLC", "LP", "NV", "BV", "AB", "ASA",
    "AS", "A/S", "OY", "OYJ", "SE", "SL", "CO", "COMPANY",
}

# Generic endings stripped after legal suffixes: "CARREFOUR GROUP" -> "CARREFOUR",
# and fund vintages map to the manager: "EQT IV", "CD & R FUND IX" -> "EQT", "CD & R".
GENERIC_SUFFIXES = {"GROUP", "HOLDING", "HOLDINGS", "FUND", "FUNDS", "&", "AL", "ET"}  # "ET AL"
ROMAN = re.compile(r"^(?:X{0,2})(?:IX|IV|V?I{0,3})$")

_PAREN = re.compile(r"\([^)]*\)?")          # "(II)", "(SEE ECSC.1336)", unclosed "(IV"
_BALANCED_PAREN = re.compile(r"\([^()]*\)")  # innermost "(...)", removed repeatedly for nesting
_TRAILING_JV = re.compile(r"^JV\s+|\s+JV$")
_INITIALS = re.compile(r"\b(?:[A-Z] )+[A-Z]\b")  # "A P MOLLER" -> "AP MOLLER"
# A/S is a legal suffix, so its internal slash is not a participant separator.
# Match the suffix only at the end of a title part; leave ordinary slashes alone.
_SLASH_LEGAL_SUFFIX = re.compile(r"(?<=\s)(?:A/S|NV/SA|SA/NV)(?=\s*(?:/|$))", re.IGNORECASE)

# Typographic quotes and dashes -> ASCII, so "SOTHEBY’S" matches "SOTHEBY'S".
_TYPOGRAPHIC = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-"})


def strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def strip_parens(text: str) -> str:
    """Remove "(...)" groups, including nested ones and ones containing "/"."""
    while True:
        text, n = _BALANCED_PAREN.subn(" ", text)
        if not n:
            return text


def normalise(part: str) -> str:
    """Return the canonical form of one company name, or "" if it is a placeholder."""
    name = strip_accents(part.translate(_TYPOGRAPHIC)).upper()
    name = _PAREN.sub(" ", name)
    name = name.replace('"', "").replace("'", "").replace(",", " ")
    name = re.sub(r"\.(?=\S)", "", name).replace(".", " ")  # "E.ON" -> "EON", "A. P." -> "A P"
    name = re.sub(r"\s*-\s*", "-", name)
    name = re.sub(r"\s*&\s*", " & ", name)
    name = re.sub(r"\s+", " ", name).strip(" -")
    name = _INITIALS.sub(lambda m: m.group(0).replace(" ", ""), name)

    tokens = name.split()
    if len(tokens) > 1 and tokens[0] == "THE":
        tokens.pop(0)
    while len(tokens) > 1 and (
        tokens[-1] in LEGAL_SUFFIXES or tokens[-1] in GENERIC_SUFFIXES or ROMAN.match(tokens[-1])
    ):
        tokens.pop()
    name = " ".join(tokens)

    if name in PLACEHOLDERS:
        return ""
    name = _TRAILING_JV.sub("", name)
    return name


def load_aliases(path: Path) -> dict[str, str]:
    """Read a hand-curated alias -> canonical mapping (both sides normalised)."""
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if not r["alias"].startswith("#")]
    return {normalise(r["alias"]): normalise(r["canonical"]) for r in rows}


def parse_title(title: str, aliases: dict[str, str] | None = None) -> list[str]:
    """Split a case title into distinct canonical company names, in title order.

    Parentheticals go before the split: "DEKRA (IV/35271)" would otherwise yield "35271)".
    Protect A/S as AS before splitting; normalise() then strips the legal suffix.
    """
    aliases = aliases or {}
    names = []
    title = _SLASH_LEGAL_SUFFIX.sub(lambda m: 'AS' if m[0].upper() == 'A/S' else 'NV',
                                    strip_parens(title))
    for part in title.split("/"):
        name = normalise(part)
        name = aliases.get(name, name)
        if name and name not in names:
            names.append(name)
    return names


def parse_participants(meta: dict, title: str, aliases: dict[str, str] | None = None) -> tuple[list[str], str, list[str]]:
    """Prefer structured entries; fall back only to titles with participant separators.

    EC entries sometimes contain several slash-separated participants. Keep each
    original entry for audit, then apply the same formatting/identity rules to
    both sources. A nonempty structured field is authoritative even if cleaning
    subsequently removes its placeholders.
    """
    raw = meta.get('caseCompanies') or []
    if isinstance(raw, str):
        raw = [raw]
    entries = [value for value in raw if isinstance(value, str) and value.strip()
               and value.strip().lower() not in {'null', 'nan'}]
    if entries:
        names = [name for entry in entries for name in parse_title(entry.strip(), aliases)]
        return list(dict.fromkeys(names)), 'caseCompanies', entries
    protected_title = _SLASH_LEGAL_SUFFIX.sub('LEGALFORM', strip_parens(title))
    if '/' in protected_title:
        return parse_title(title.strip(), aliases), 'title_fallback', []
    return [], 'unavailable', []


def spelling_key(name: str) -> str:
    """Names that differ only in spaces or hyphens share a key: "DU PONT", "DUPONT"."""
    return re.sub(r"[\s\-]", "", name)


def spelling_variants(name_lists) -> dict[str, str]:
    """Map each spacing/hyphen variant to the group's most frequent spelling.

    Ties go to the alphabetically first spelling. Only names that need renaming are returned.
    """
    counts: dict[str, int] = {}
    for names in name_lists:
        for name in names:
            counts[name] = counts.get(name, 0) + 1
    groups: dict[str, list[str]] = {}
    for name in counts:
        groups.setdefault(spelling_key(name), []).append(name)
    mapping = {}
    for members in groups.values():
        canonical = min(members, key=lambda n: (-counts[n], n))
        mapping.update({n: canonical for n in members if n != canonical})
    return mapping
