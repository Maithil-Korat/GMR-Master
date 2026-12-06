from __future__ import annotations

import json
import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, Field

import database
import gemini
import logger
import rules

CHUNK_SIZE = 20

TaxonomyQuality = Literal[
    "VERIFIED_CLEAN",
    "NORMALIZED_FIXED",
    "SPARSE_INPUT",
    "UNGROUNDED_FLAG",
    "FLAGGED_NO_TAXONOMY",
]

BOOK2_CODES: dict[str, str] = {
    "Branded Locations>Accessories": "1010",
    "Branded Locations>Apparel": "1011",
    "Branded Locations>Eyewear": "1012",
    "Branded Locations>Fragrance": "1013",
    "Branded Locations>Gift With Purchase": "1014",
    "Branded Locations>Home/Car Fragrances": "1015",
    "Branded Locations>Jewellery": "1016",
    "Branded Locations>Makeup/Cosmetics": "1017",
    "Branded Locations>Skincare": "1018",
    "Branded Locations>Toiletries": "1019",
    "Branded Locations>Travel Set": "1020",
    "Branded Locations>Watches": "1021",
    "Branded Locations>Writing Equipments": "1022",
    "Confectionery>Beverages": "1110",
    "Confectionery>Candy": "1111",
    "Confectionery>Chocolates": "1112",
    "Confectionery>Gift With Purchase": "1113",
    "Confectionery>Gums & mints": "1114",
    "Confectionery>Health & Wellness": "1115",
    "Confectionery>Savoury & Sweet Snacks": "1116",
    "Confectionery>Spices & Condiments": "1117",
    "Destination & Souvenirs>Apparel & Accessories": "1210",
    "Destination & Souvenirs>Books, Guides & Media": "1211",
    "Destination & Souvenirs>Gift With Purchase": "1212",
    "Destination & Souvenirs>Handicrafts & Art": "1213",
    "Destination & Souvenirs>Home Décor & Lifestyle": "1214",
    "Destination & Souvenirs>Local Beverages": "1215",
    "Destination & Souvenirs>Local Food & Confectionery": "1216",
    "Destination & Souvenirs>Seasonal & Festival": "1217",
    "Destination & Souvenirs>Spices & Condiments": "1218",
    "Destination & Souvenirs>Stationery & Collectibles": "1219",
    "Destination & Souvenirs>Toys & Games": "1220",
    "Fashion, Lifestyle & Accessories>Accessories": "1310",
    "Fashion, Lifestyle & Accessories>Apparel": "1311",
    "Fashion, Lifestyle & Accessories>Electronics": "1312",
    "Fashion, Lifestyle & Accessories>Eyewear": "1313",
    "Fashion, Lifestyle & Accessories>Gift With Purchase": "1314",
    "Fashion, Lifestyle & Accessories>Jewellery": "1315",
    "Fashion, Lifestyle & Accessories>Stationery & Gifts": "1316",
    "Fashion, Lifestyle & Accessories>Toys & Games": "1317",
    "Fashion, Lifestyle & Accessories>Watches": "1318",
    "Fashion, Lifestyle & Accessories>Writing Equipments": "1319",
    "Household & Cleaning>Cleaning": "1410",
    "Household & Cleaning>Gift With Purchase": "1411",
    "Liquor>American Whiskey": "1510",
    "Liquor>Aperitifs & Vermouth": "1511",
    "Liquor>Bitters": "1512",
    "Liquor>Brandy & Cognac": "1513",
    "Liquor>Gift With Purchase": "1514",
    "Liquor>Gin": "1515",
    "Liquor>Indian Spirits": "1516",
    "Liquor>Irish Whiskey": "1517",
    "Liquor>Japanese Whiskey": "1518",
    "Liquor>Liqueurs & Cordials": "1519",
    "Liquor>Non-Alcoholic (0.0%)": "1520",
    "Liquor>Other Whiskey": "1521",
    "Liquor>Ready to Drink": "1522",
    "Liquor>Rum": "1523",
    "Liquor>Sake": "1524",
    "Liquor>Scotch Whisky": "1525",
    "Liquor>Tequila & Mezcal": "1526",
    "Liquor>Vodka": "1527",
    "Liquor>Wine": "1528",
    "Non-Saleable Items>Carry Bags": "1610",
    "Non-Saleable Items>Display Material": "1611",
    "Non-Saleable Items>Marketing Material": "1612",
    "Non-Saleable Items>Stationery": "1613",
    "Perfumes & Cosmetics>Baby Care": "1710",
    "Perfumes & Cosmetics>Fragrance": "1711",
    "Perfumes & Cosmetics>Gift With Purchase": "1712",
    "Perfumes & Cosmetics>Home/Car Fragrances": "1713",
    "Perfumes & Cosmetics>Makeup/Cosmetics": "1714",
    "Perfumes & Cosmetics>Skincare": "1715",
    "Perfumes & Cosmetics>Toiletries": "1716",
    "Perfumes & Cosmetics>Travel Set": "1717",
    "Tobacco>Cigarettes": "1810",
    "Tobacco>Cigars": "1811",
    "Tobacco>Gift With Purchase": "1812",
    "Tobacco>Heated Tobacco & Vaping": "1813",
    "Tobacco>Loose & Pipe Tobacco": "1814",
    "Tobacco>Shisha & Hookah": "1815",
    "Tobacco>Smokeless Tobacco & Snus": "1816",
    "Tobacco>Smoking Accessories": "1817",
}

BRANDED_TESTER_PATH = "Branded Locations>Accessories>Samples"

_FASHION = "Fashion, Lifestyle & Accessories"
_PNC = "Perfumes & Cosmetics"
_DEST = "Destination & Souvenirs"

PRODUCT_TYPE_SCOPE: dict[str, tuple[str, ...]] = {
    "Whisky": (
        "Liquor>Scotch Whisky", "Liquor>American Whiskey", "Liquor>Irish Whiskey",
        "Liquor>Japanese Whiskey", "Liquor>Other Whiskey", "Liquor>Indian Spirits",
    ),
    "Vodka": ("Liquor>Vodka", "Liquor>Indian Spirits"),
    "Gin": ("Liquor>Gin", "Liquor>Indian Spirits"),
    "Rum": ("Liquor>Rum", "Liquor>Indian Spirits"),
    "Tequila & Mezcal": ("Liquor>Tequila & Mezcal",),
    "Brandy & Cognac": ("Liquor>Brandy & Cognac", "Liquor>Indian Spirits"),
    "Aperitifs & Vermouth": ("Liquor>Aperitifs & Vermouth", "Liquor>Bitters"),
    "Liqueurs & Cordials": ("Liquor>Liqueurs & Cordials", "Liquor>Indian Spirits"),
    "Wine & Champagne": ("Liquor>Wine", "Liquor>Sake"),
    "Non-Alcoholic (0.0%)": ("Liquor>Non-Alcoholic (0.0%)",),
    "Ready to Drink": ("Liquor>Ready to Drink", "Liquor>Indian Spirits"),
    "Tech Accessories": (f"{_FASHION}>Accessories", f"{_FASHION}>Electronics"),
    "Accessories": (f"{_FASHION}>Accessories",),
    "Apparel": (f"{_FASHION}>Apparel",),
    "Footwear": (f"{_FASHION}>Apparel", f"{_FASHION}>Accessories", f"{_DEST}>Apparel & Accessories"),
    "Eyewear": (f"{_FASHION}>Eyewear",),
    "Jewellery": (f"{_FASHION}>Jewellery",),
    "Watches": (f"{_FASHION}>Watches",),
    "Writing Instruments": (f"{_FASHION}>Writing Equipments",),
    "Stationery & Gifts": (f"{_FASHION}>Stationery & Gifts", f"{_DEST}>Stationery & Collectibles"),
    "Toys, Games & Plush": (f"{_FASHION}>Toys & Games", f"{_DEST}>Toys & Games"),
    "Fragrance": (f"{_PNC}>Fragrance", f"{_PNC}>Travel Set"),
    "Home Fragrance": (f"{_PNC}>Home/Car Fragrances",),
    "Makeup": (f"{_PNC}>Makeup/Cosmetics", f"{_PNC}>Skincare"),
    "Personal Care": (f"{_PNC}>Skincare", f"{_PNC}>Toiletries", f"{_PNC}>Baby Care", f"{_PNC}>Travel Set"),
    "Detergents & Liquids": ("Household & Cleaning>Cleaning",),
    "Beverages": ("Confectionery>Beverages",),
    "Candy": ("Confectionery>Candy",),
    "Chocolates": ("Confectionery>Chocolates",),
    "Gums & mints": ("Confectionery>Gums & mints",),
    "Health & Wellness": ("Confectionery>Health & Wellness",),
    "Savoury & Sweet Snacks": ("Confectionery>Savoury & Sweet Snacks",),
    "Books, Guides & Media": (f"{_DEST}>Books, Guides & Media",),
    "Handicrafts & Art": (f"{_DEST}>Handicrafts & Art",),
    "Home Décor & Lifestyle": (f"{_DEST}>Home Décor & Lifestyle",),
    "Local Food & Confectionery": (
        f"{_DEST}>Local Food & Confectionery", f"{_DEST}>Local Beverages", f"{_DEST}>Spices & Condiments"
    ),
    "Seasonal & Festival": (f"{_DEST}>Seasonal & Festival",),
    "Cigarettes": ("Tobacco>Cigarettes",),
    "Cigars": ("Tobacco>Cigars",),
    "Heated Tobacco & Vaping": ("Tobacco>Heated Tobacco & Vaping",),
    "Loose & Pipe Tobacco": ("Tobacco>Loose & Pipe Tobacco",),
    "Shisha & Hookah": ("Tobacco>Shisha & Hookah",),
    "Smokeless Tobacco & Snus": ("Tobacco>Smokeless Tobacco & Snus",),
    "Smoking Accessories": ("Tobacco>Smoking Accessories",),
}

PRODUCT_TYPE_EXTRA_SEGMENTS: dict[str, tuple[str, tuple[str, ...]]] = {
    "Personal Care": (f"{_PNC}>Fragrance", ("Deodorant", "Body Mist")),
}

INDIAN_SPIRITS_SUBTYPE: dict[str, tuple[str, ...]] = {
    "Whisky": ("Whisky",),
    "Vodka": ("Vodka",),
    "Gin": ("Gin",),
    "Rum": ("Rum",),
    "Brandy & Cognac": ("Brandy",),
    "Liqueurs & Cordials": ("Liqueurs",),
    "Ready to Drink": ("Ready to Drink",),
}

_LEVEL1_COLUMN_RE = re.compile(
    r"\[(?:level\s*1|channel|store\s*type|division|department|category\s*group|vertical)\s*:\s*([^\]]+)\]",
    re.IGNORECASE,
)

ID_CLASSIFIER_SYSTEM = """You are the GMR Authoritative Taxonomy Classifier.
Select the single most accurate integer `candidate_id` from the numbered CANDIDATE TAXONOMY TABLE provided in the prompt for every product row.

Strict Rules:
1. Return `candidate_id` as an exact integer index from the provided CANDIDATE TAXONOMY TABLE.
2. Return `candidate_id = -1` ONLY if zero paths in the table can reasonably represent the product category.
3. If Item Type is Non-Saleable, select the matching Tester, Samples, Blotter, Gift With Purchase, or Display path.
4. Prefer specific leaf paths over 'Others' whenever a specific match exists.
5. Respect `detected_gender` when present. Never infer gender solely from a multi-gender brand name (e.g., Hugo Boss, Gucci, Burberry).
6. 'MAC', 'M.A.C', and 'MACS' are the brand MAC Cosmetics — never choose a Mascara path unless the product itself is mascara.
7. Preserve every `row_id` exactly."""


def canonical_tax_key(path: str) -> str:
    text = str(path or "").strip()
    if not text:
        return ""
    text = re.sub(r"[\u2010\u2011\u2012\u2013\u2014\u2212]", "-", text)
    text = re.sub(r"[\u2018\u2019`]", "'", text)
    text = re.sub(r"\s*[\r\n]+\s*", "-", text)
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    parts = [re.sub(r"\s+", " ", seg).strip().casefold() for seg in text.split(">")]
    return ">".join(p for p in parts if p)


def _dehyphen_key(canonical: str) -> str:
    return re.sub(r"\s+", " ", canonical.replace("-", " ")).strip()


class TaxonomyTree:
    _instance: TaxonomyTree | None = None

    def __init__(self, excel_path: str | Path = "all_categories.xlsx"):
        path = Path(excel_path)
        if not path.exists():
            raise FileNotFoundError(f"Taxonomy source not found: {path}")
        frame = pd.read_excel(path, header=None, dtype=str, engine="openpyxl")
        self.all_paths: list[str] = [
            p.strip() for p in frame.iloc[:, 0].dropna().astype(str).tolist() if p.strip()
        ]
        self.unique_paths: list[str] = list(dict.fromkeys(self.all_paths))
        self.path_set: set[str] = set(self.unique_paths)

        self.canonical_map: dict[str, str] = {}
        self.dehyphen_map: dict[str, str] = {}
        for exact in self.unique_paths:
            ck = canonical_tax_key(exact)
            self.canonical_map.setdefault(ck, exact)
            self.dehyphen_map.setdefault(_dehyphen_key(ck), exact)

        self._scope_cache: dict[tuple[str, str | None], list[str] | None] = {}

    @classmethod
    def get_instance(cls, excel_path: str | Path = "all_categories.xlsx") -> TaxonomyTree:
        if cls._instance is None:
            cls._instance = cls(excel_path)
        return cls._instance

    def resolve_exact(self, candidate: str | None) -> str | None:
        raw = str(candidate or "").strip()
        if not raw or raw in {"None", "NA", "N/A"}:
            return None
        if raw in self.path_set:
            return raw
        ck = canonical_tax_key(raw)
        if ck in self.canonical_map:
            return self.canonical_map[ck]
        return self.dehyphen_map.get(_dehyphen_key(ck))

    def search(self, query: str = "", product_type: str | None = None, limit: int = 75) -> list[str]:
        pool = self.scope_for_product_type(product_type, None) or self.unique_paths
        q = query.strip().casefold()
        if not q:
            return pool[:limit]
        tokens = q.split()
        matched = [p for p in pool if all(tok in p.casefold() for tok in tokens)]
        if not matched and pool is not self.unique_paths:
            matched = [p for p in self.unique_paths if all(tok in p.casefold() for tok in tokens)]
        return matched[:limit]

    def scope_for_product_type(self, product_type: str | None, level1_hint: str | None) -> list[str] | None:
        cache_key = (str(product_type or ""), level1_hint)
        if cache_key not in self._scope_cache:
            self._scope_cache[cache_key] = self._build_scope(product_type, level1_hint)
        return self._scope_cache[cache_key]

    def _build_scope(self, product_type: str | None, level1_hint: str | None) -> list[str] | None:
        pt = str(product_type or "").strip()
        entries = PRODUCT_TYPE_SCOPE.get(pt)
        if not entries:
            return None

        if level1_hint:
            level2_names = {entry.split(">", 1)[1] for entry in entries}
            pool = [
                p for p in self.unique_paths
                if p.startswith(f"{level1_hint}>") and len(p.split(">")) > 1 and p.split(">")[1] in level2_names
            ]
            if not pool:
                return self._build_scope(pt, None)
        else:
            wanted = set(entries)
            pool = [p for p in self.unique_paths if ">".join(p.split(">")[:2]) in wanted]

        subtypes = INDIAN_SPIRITS_SUBTYPE.get(pt)
        pool = [
            p for p in pool
            if not p.startswith("Liquor>Indian Spirits>")
            or (subtypes is not None and len(p.split(">")) > 2 and p.split(">")[2] in subtypes)
        ]

        extra = PRODUCT_TYPE_EXTRA_SEGMENTS.get(pt)
        if extra:
            prefix, segments = extra
            if level1_hint:
                prefix = f"{level1_hint}>{prefix.split('>', 1)[1]}"
            have = set(pool)
            pool += [
                p for p in self.unique_paths
                if p.startswith(prefix + ">") and p not in have and set(p.split(">")[2:]) & set(segments)
            ]

        order = {
            (entry.split(">", 1)[1] if level1_hint else entry): i
            for i, entry in enumerate(entries)
        }
        pool.sort(
            key=lambda p: order.get(
                p.split(">")[1] if level1_hint else ">".join(p.split(">")[:2]),
                len(order),
            )
        )
        return pool or None

    def filter_candidates(
        self,
        level1_hint: str | None,
        product_type: str | None,
        item_type: str | None,
        gender: str | None = None,
        allow_mascara: bool = True,
    ) -> list[str]:
        scope = self.scope_for_product_type(product_type, level1_hint)

        if item_type == "Non-Saleable":
            ns_terms = (
                "tester", "blotter", "gift with purchase", "gwp", "display",
                "dummy", "carry bags", "marketing material", "sample",
            )
            ns_all = [p for p in self.unique_paths if any(t in p.casefold() for t in ns_terms)]
            if scope:
                in_scope = set(scope)
                scope_l1 = {p.split(">")[0] for p in scope}
                narrowed = [
                    p for p in ns_all
                    if p in in_scope
                    or p.startswith("Non-Saleable Items>")
                    or (p.split(">")[0] in scope_l1 and len(p.split(">")) > 1 and p.split(">")[1] == "Gift With Purchase")
                ]
                candidates = narrowed or ns_all
            else:
                candidates = ns_all
        elif scope:
            candidates = list(scope)
            non_sample = [
                p for p in candidates
                if not p.endswith((">Tester", ">Samples", ">Blotter"))
                and ">Gift With Purchase" not in p
                and not p.startswith("Non-Saleable Items>")
            ]
            if non_sample:
                candidates = non_sample
        else:
            candidates = [
                p for p in self.unique_paths
                if not (p.startswith("Destination & Souvenirs>") or p.startswith("Branded Locations>"))
            ]
            if product_type:
                pt_clean = product_type.split("&")[0].strip().casefold()
                pt_filtered = [p for p in candidates if pt_clean in p.casefold()]
                if pt_filtered:
                    candidates = pt_filtered

        if gender:
            matching = [p for p in candidates if rules.path_gender(p) in (None, gender)]
            if matching:
                candidates = matching

        if not allow_mascara:
            candidates = [p for p in candidates if ">Mascara>" not in p]

        return candidates


class SingleTaxonomyChoice(BaseModel):
    row_id: int
    candidate_id: int
    confidence: float = Field(default=0.95, ge=0.0, le=1.0)
    notes: str = ""


class BatchTaxonomyChoiceResponse(BaseModel):
    items: list[SingleTaxonomyChoice]


def _choice_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "row_id": {"type": "integer"},
                        "candidate_id": {"type": "integer"},
                        "confidence": {"type": "number"},
                        "notes": {"type": "string"},
                    },
                    "required": ["row_id", "candidate_id"],
                },
            }
        },
        "required": ["items"],
    }


def decompose_taxonomy(path: str) -> dict[str, str]:
    if not path:
        return {"level1": "", "level2": "", "level3": "", "level4": "", "level5": ""}
    parts = [part.strip() for part in path.split(">")]
    return {
        "level1": parts[0] if len(parts) > 0 else "",
        "level2": parts[1] if len(parts) > 1 else "",
        "level3": parts[2] if len(parts) > 2 else "",
        "level4": parts[3] if len(parts) > 3 else "",
        "level5": parts[4] if len(parts) > 4 else "",
    }


def lookup_base_code(level1: str, level2: str) -> str:
    if not level1 or not level2:
        return "UNMAPPED"
    return BOOK2_CODES.get(f"{level1}>{level2}".strip(), "UNMAPPED")


def detect_level1_hint(row: dict[str, Any]) -> str | None:
    explicit_l1 = str(row.get("Level 1") or "").strip()
    if explicit_l1 in {"Branded Locations", "Destination & Souvenirs"}:
        return explicit_l1

    raw = str(row.get("Universal_Raw_Context", "") or "")
    for m in _LEVEL1_COLUMN_RE.finditer(raw):
        val = m.group(1).casefold()
        if "branded location" in val:
            return "Branded Locations"
        if "destination" in val or "souvenir" in val:
            return "Destination & Souvenirs"
    return None


def is_branded_tester(row: dict[str, Any], tree: TaxonomyTree) -> bool:
    return (
        detect_level1_hint(row) == "Branded Locations"
        and rules.is_tester(row)
        and BRANDED_TESTER_PATH in tree.path_set
    )


def enforce_rules(row: dict[str, Any], tax: str, tree: TaxonomyTree) -> tuple[str, bool, list[str]]:
    notes: list[str] = []
    review = False

    if is_branded_tester(row, tree):
        if tax != BRANDED_TESTER_PATH:
            notes.append(f"Branded Locations tester mapped to {BRANDED_TESTER_PATH}.")
        return BRANDED_TESTER_PATH, False, notes

    effective_gender = rules.detect_gender(row, allow_attribute_gender=True)
    current = rules.path_gender(tax)

    if current in ("Men", "Women", "Unisex"):
        if effective_gender in ("Men", "Women", "Unisex") and effective_gender != current:
            fixed = rules.swap_gender(tax, effective_gender, tree.path_set)
            if fixed:
                notes.append(f"Gender aligned {current} -> {effective_gender}.")
                tax = fixed
            else:
                review = True
                notes.append(f"Detected gender {effective_gender} differs from path gender {current}.")
        elif not effective_gender and current in ("Men", "Women"):
            review = True
            notes.append(f"Gender '{current}' was not explicitly confirmed in source text.")

    if ">Mascara>" in tax and not rules.has_mascara_evidence(row):
        review = True
        notes.append("Mascara path selected without MASCARA/MASC/MSCR in source (MAC is a brand).")

    return tax, review, notes


def run(
    file_id: str,
    excel_path: str | Path = "all_categories.xlsx",
    api: Any | None = None,
    row_ids: list[str] | None = None,
    operator_hint: str = "",
    job_manager: Any | None = None,
    **_: Any,
) -> list[dict[str, Any]]:
    tree = TaxonomyTree.get_instance(excel_path)
    all_rows = database.rows(file_id)
    selected = {str(v) for v in row_ids} if row_ids else None
    rows = [r for r in all_rows if selected is None or r["Sr. no."] in selected]
    if not rows:
        return []

    service = api or gemini.build_client("Taxonomy Mapping")
    schema = _choice_schema()
    total = len(rows)
    hint_block = f"\nOperator Override Hint: {operator_hint.strip()}\n" if operator_hint.strip() else ""

    grouped_rows: dict[tuple[str | None, str, str, str | None, bool], list[dict[str, Any]]] = {}
    auto_resolved: dict[int, tuple[str, str]] = {}

    for r in rows:
        rid = int(r["Sr. no."])
        if is_branded_tester(r, tree):
            auto_resolved[rid] = (BRANDED_TESTER_PATH, "Branded Locations tester rule.")
            continue
        l1_hint = detect_level1_hint(r)
        pt = str(r.get("Product Type") or "")
        it = str(r.get("Item Type") or "Saleable")
        gender = rules.detect_gender(r, allow_attribute_gender=True)
        mascara_ok = rules.has_mascara_evidence(r)
        grouped_rows.setdefault((l1_hint, pt, it, gender, mascara_ok), []).append(r)

    tasks: list[tuple[list[str], list[dict[str, Any]]]] = []
    for (l1_hint, pt, it, gender, mascara_ok), grp in grouped_rows.items():
        cands = tree.filter_candidates(l1_hint, pt, it, gender=gender, allow_mascara=mascara_ok)
        if not cands:
            cands = tree.filter_candidates(None, pt, it, gender=None, allow_mascara=mascara_ok)
        for i in range(0, len(grp), CHUNK_SIZE):
            tasks.append((cands, grp[i : i + CHUNK_SIZE]))

    def _classify_chunk(task: tuple[list[str], list[dict[str, Any]]]) -> list[tuple[int, str, str]]:
        cands, chunk = task
        if not cands:
            return [(int(r["Sr. no."]), "", "No candidate taxonomies found for Product Type.") for r in chunk]
        if len(cands) == 1:
            return [(int(r["Sr. no."]), cands[0], "") for r in chunk]

        cand_table = "\n".join(f"{idx}: {path}" for idx, path in enumerate(cands))
        items_payload = []
        for r in chunk:
            attrs = r.get("Attributes Pass 2") or r.get("Attributes Pass 1") or {}
            compact_attrs = {k: v for k, v in attrs.items() if v and v != "NA"}
            items_payload.append({
                "row_id": int(r["Sr. no."]),
                "item_type": r.get("Item Type", "Saleable"),
                "product_type": r.get("Product Type", ""),
                "title": r.get("Title Pass 2") or r.get("Title Pass 1") or r.get("Combined Description", ""),
                "detected_gender": rules.detect_gender(r, allow_attribute_gender=True),
                "attributes": compact_attrs,
            })

        prompt = (
            f"CANDIDATE TAXONOMY TABLE (0 to {len(cands) - 1}):\n{cand_table}\n"
            f"{hint_block}\n"
            f"Classify these {len(chunk)} products by returning their exact integer `candidate_id`:\n"
            f"{json.dumps(items_payload, ensure_ascii=False)}"
        )
        raw = gemini.generate_json(
            service,
            model=gemini.MAIN_MODEL,
            prompt=prompt,
            system_instruction=ID_CLASSIFIER_SYSTEM,
            response_schema=schema,
            thinking_budget=0,
            stage="TAXONOMY",
        )
        parsed = BatchTaxonomyChoiceResponse.model_validate(raw).items
        by_rid = {p.row_id: p for p in parsed}

        out: list[tuple[int, str, str]] = []
        missing_rows = []
        for r in chunk:
            rid = int(r["Sr. no."])
            choice = by_rid.get(rid)
            if choice is None:
                missing_rows.append(r)
                continue
            cid = choice.candidate_id
            if 0 <= cid < len(cands):
                out.append((rid, cands[cid], choice.notes))
            else:
                out.append((rid, "", choice.notes or "Model returned -1 / no fitting taxonomy."))

        if missing_rows and len(chunk) > 1:
            for single in missing_rows:
                out.extend(_classify_chunk((cands, [single])))
        elif missing_rows:
            for single in missing_rows:
                out.append((int(single["Sr. no."]), "", "Row omitted by model."))
        return out

    if job_manager:
        job_manager.set(file_id, "RUNNING", "TAXONOMY", 0, f"Mapping taxonomies: 0/{total}", progress_counter=f"0/{total}")

    resolved_map: dict[int, tuple[str, str]] = dict(auto_resolved)
    done = len(auto_resolved)

    with ThreadPoolExecutor(max_workers=gemini.MAX_WORKERS) as pool:
        futures = [pool.submit(_classify_chunk, t) for t in tasks]
        for fut in as_completed(futures):
            if job_manager and job_manager.is_cancelled(file_id):
                return []
            chunk_res = fut.result()
            for rid, path_val, note in chunk_res:
                resolved_map[rid] = (path_val, note)
            done += len(chunk_res)
            if job_manager:
                pct = int((min(done, total) / max(1, total)) * 100)
                job_manager.set(
                    file_id, "RUNNING", "TAXONOMY", pct,
                    f"Mapped {min(done, total)}/{total} taxonomies",
                    progress_counter=f"{min(done, total)}/{total}",
                )

    drafts, audits = [], []
    for r in rows:
        rid = int(r["Sr. no."])
        raw_tax, model_note = resolved_map.get(rid, ("", "Unresolved taxonomy."))
        exact_tax = tree.resolve_exact(raw_tax) or ""

        if not exact_tax:
            drafts.append({"row_id": str(rid), "gmr_taxonomy": "", "evidence": []})
            audits.append({
                "row_id": str(rid),
                "gmr_taxonomy": "",
                "levels": decompose_taxonomy(""),
                "base_code_2digit": "UNMAPPED",
                "quality_flag": "FLAGGED_NO_TAXONOMY",
                "review_required": True,
                "audit_notes": model_note or "No valid path matched in all_categories.xlsx.",
            })
            continue

        final_tax, rule_review, rule_notes = enforce_rules(r, exact_tax, tree)
        final_tax = tree.resolve_exact(final_tax) or exact_tax
        flag: TaxonomyQuality = "NORMALIZED_FIXED" if final_tax != exact_tax else "VERIFIED_CLEAN"

        levels = decompose_taxonomy(final_tax)
        base_code = lookup_base_code(levels["level1"], levels["level2"])
        review = rule_review
        notes_list = list(rule_notes)
        if base_code == "UNMAPPED":
            review = True
            notes_list.append(f"Unmapped 4-digit base code for {levels['level1']}>{levels['level2']}.")

        drafts.append({"row_id": str(rid), "gmr_taxonomy": final_tax, "evidence": []})
        audits.append({
            "row_id": str(rid),
            "gmr_taxonomy": final_tax,
            "levels": levels,
            "base_code_2digit": base_code,
            "quality_flag": flag,
            "review_required": review,
            "audit_notes": " ".join(notes_list).strip(),
        })

    batch_tag = "taxonomy-id-v3"
    database.update_taxonomy_drafts(file_id, batch_tag, drafts)
    database.update_taxonomy_audits(file_id, batch_tag, audits)
    if job_manager:
        job_manager.bump_version(file_id)
    logger.event("TAXONOMY", "stored", file_id=file_id, rows=len(audits))
    return audits
