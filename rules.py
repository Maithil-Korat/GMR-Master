"""Deterministic, rule-based guards applied around the Gemini stages."""
from __future__ import annotations

import re
from typing import Any

LIQUOR_TYPES = {
    "Whisky", "Vodka", "Gin", "Rum", "Tequila & Mezcal", "Brandy & Cognac",
    "Aperitifs & Vermouth", "Liqueurs & Cordials", "Wine & Champagne",
    "Non-Alcoholic (0.0%)", "Ready to Drink",
}

_NUM = r"\d+(?:[.,]\d+)?"
_UNIT = r"(?:ml|cl|ltrs?|litres?|liters?|lt|l|fl\.?\s*oz|oz)"
_PACK = re.compile(rf"(?<![\w.,])({_NUM})\s*[x×]\s*({_NUM})\s*({_UNIT})(?![A-Za-z])", re.IGNORECASE)
_SINGLE = re.compile(rf"(?<![\w.,])({_NUM})\s*({_UNIT})(?![A-Za-z])", re.IGNORECASE)

_CL_PER_UNIT = {"ml": 0.1, "cl": 1.0, "l": 100.0, "oz": 2.9574}
_BARE_NUMBER_ML_THRESHOLD = 500
_STANDARD_CL = (3, 5, 10, 18.7, 20, 35, 37.5, 50, 70, 75, 100, 150, 175, 200, 300)

SHORTHAND_JARGON_RE = re.compile(
    r"\b(?:SPa|BkP|SGo|HSHR|RDOB|MQT|MTB|FI/CS|WA_|AP_|FB_|ACC_)\b"
)


def is_liquor(product_type: object) -> bool:
    return str(product_type or "").strip() in LIQUOR_TYPES


def _unit_key(unit: str) -> str:
    u = re.sub(r"[\s.]", "", unit.casefold())
    if u.endswith("oz"):
        return "oz"
    if u in {"ml", "cl"}:
        return u
    return "l"


def _fmt_cl(value: float) -> str:
    text = f"{value:.2f}".rstrip("0").rstrip(".")
    return f"{text}CL"


def _to_float(raw: str) -> float:
    return float(raw.replace(",", "."))


def _snap_standard_size(cl: float) -> float:
    nearest = min(_STANDARD_CL, key=lambda size: abs(size - cl))
    return float(nearest) if abs(nearest - cl) / nearest <= 0.02 else cl


def to_cl(text: object) -> str:
    value = str(text or "")

    def pack(match: re.Match[str]) -> str:
        count = match.group(1)
        cl = _to_float(match.group(2)) * _CL_PER_UNIT[_unit_key(match.group(3))]
        return f"{count}x{_fmt_cl(cl)}"

    def single(match: re.Match[str]) -> str:
        unit = _unit_key(match.group(2))
        cl = _to_float(match.group(1)) * _CL_PER_UNIT[unit]
        if unit == "oz":
            cl = _snap_standard_size(cl)
        return _fmt_cl(cl)

    value = _PACK.sub(pack, value)
    return _SINGLE.sub(single, value)


def liquor_cl(text: object, product_type: object) -> str:
    return to_cl(text) if is_liquor(product_type) else str(text or "")


def cl_attribute(text: str) -> str:
    converted = to_cl(text)
    if converted != text:
        return converted
    if re.fullmatch(_NUM, text.strip()):
        number = _to_float(text.strip())
        if number > _BARE_NUMBER_ML_THRESHOLD:
            return _fmt_cl(number / 10)
    return text


# ---------------------------------------------------------------------------
# Gender Detection & Path Matching (Includes Kids: Boys & Kids: Girls)
# ---------------------------------------------------------------------------

GENDERS = ("Men", "Women", "Unisex", "Kids", "Boys", "Girls", "Kids: Boys", "Kids: Girls")
_KIDS_SEGMENTS = {"Kids", "Boys", "Girls", "Kids: Boys", "Kids: Girls"}

_WOMEN_RE = re.compile(
    r"(?<![\w-])(women'?s?|woman'?s?|ladies|lady|female|femme|donna|for\s+her|pour\s+elle|pour\s+femme)(?![\w-])",
    re.IGNORECASE,
)
_MEN_RE = re.compile(
    r"(?<![\w-])(men'?s?|man|male|gents?|gentlemen|homme|uomo|hombre|for\s+him|pour\s+lui|pour\s+homme)(?![\w-])",
    re.IGNORECASE,
)
_UNISEX_RE = re.compile(r"(?<![\w-])(unisex|gender[\s-]?neutral)(?![\w-])", re.IGNORECASE)
_KIDS_RE = re.compile(r"(?<![\w-])(kids?|girls?|boys?|junior|infant|baby)(?![\w-])", re.IGNORECASE)

_WOMEN_CUES = re.compile(
    r"(?<![\w-])(bra|bralette|panty|panties|lingerie|dress|gown|skirt|saree|sari|kurti|blouse|"
    r"leggings?|bikini|tankini|camisole|shapewear)(?![\w-])",
    re.IGNORECASE,
)
_MEN_CUES = re.compile(
    r"(?<![\w-])(boxers?|trunks?|tuxedo|bandhgala|dhoti|cufflinks?|aftershave)(?![\w-])",
    re.IGNORECASE,
)

_GENDER_COLUMN_RE = re.compile(
    r"\[(?:gender|sex|department|dept\.?|division|class|group|item group)\s*:\s*([^\]]*)\]",
    re.IGNORECASE,
)


def _scan(text: str) -> str | None:
    if not text:
        return None
    if _KIDS_RE.search(text):
        return "Kids"
    if _UNISEX_RE.search(text):
        return "Unisex"
    women = bool(_WOMEN_RE.search(text))
    men = bool(_MEN_RE.search(text))
    if women and not men:
        return "Women"
    if men and not women:
        return "Men"
    return None


def _scan_cues(text: str) -> str | None:
    women = bool(_WOMEN_CUES.search(text))
    men = bool(_MEN_CUES.search(text))
    if women and not men:
        return "Women"
    if men and not women:
        return "Men"
    return None


def detect_gender(row: dict[str, Any], allow_attribute_gender: bool = False) -> str | None:
    raw = str(row.get("Universal_Raw_Context", "") or "")
    for match in _GENDER_COLUMN_RE.finditer(raw):
        found = _scan(match.group(1))
        if found:
            return found

    description = " ".join(
        str(row.get(key, "") or "")
        for key in ("Combined Description", "Secondary Product Description")
    )
    title = str(row.get("Title Pass 2") or row.get("Title Pass 1") or "")
    for text in (description, title):
        found = _scan(text)
        if found:
            return found

    cue = _scan_cues(f"{description} {title}")
    if cue:
        return cue

    if allow_attribute_gender:
        attrs = row.get("Attributes Pass 2") or row.get("Attributes Pass 1") or {}
        attr_gender = str(attrs.get("Gender", "") or "").strip()
        if attr_gender in {"Men", "Women", "Unisex", "Kids"}:
            return attr_gender
    return None


def path_gender(path: str) -> str | None:
    for part in path.split(">"):
        clean = part.strip()
        if clean in _KIDS_SEGMENTS or clean.startswith("Kids:"):
            return "Kids"
        if clean in ("Men", "Women", "Unisex"):
            return clean
    return None


def swap_gender(path: str, gender: str, valid_paths: set[str]) -> str | None:
    parts = [part.strip() for part in path.split(">")]
    for index, part in enumerate(parts):
        if part in GENDERS or part.startswith("Kids:"):
            parts[index] = gender
            candidate = ">".join(parts)
            return candidate if candidate in valid_paths else None
    return None


_MASCARA_EVIDENCE = re.compile(r"mascara|mscr|(?<![a-z])masc(?!ul)", re.IGNORECASE)

_TESTER = re.compile(
    r"tester|(?<![a-z])tstr?(?![a-z])|(?<=\dml)tst(?![a-z])|(?<=\dcl)tst(?![a-z])|"
    r"(?<=\dg)tst(?![a-z])|(?<![a-z])test\d{4,}",
    re.IGNORECASE,
)


def source_text(row: dict[str, Any]) -> str:
    text = " ".join(
        str(row.get(key, "") or "")
        for key in ("Combined Description", "Secondary Product Description")
    ).strip()
    return text or str(row.get("Universal_Raw_Context", "") or "")


def has_mascara_evidence(row: dict[str, Any]) -> bool:
    return bool(_MASCARA_EVIDENCE.search(source_text(row)))


def mentions_mascara(text: object) -> bool:
    return "mascara" in str(text or "").casefold()


def is_tester(row: dict[str, Any]) -> bool:
    text = f"{source_text(row)} {row.get('Universal_Raw_Context', '') or ''}"
    return bool(_TESTER.search(text))


def strip_size_from_marketplace_title(title: str) -> str:
    cleaned = re.sub(
        r"\b(?:\d+(?:[.,]\d+)?\s*[x×]\s*)?\d+(?:[.,]\d+)?\s*(?:CL|cl|ml|ML|g|G|kg|KG|oz|OZ|fl\.?\s*oz|L|ltr)\b",
        "",
        str(title or ""),
    )
    return re.sub(r"\s+", " ", cleaned).strip(" -/,")
