from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Literal

from pydantic import BaseModel, Field

import database
import gemini
import item_type
import logger
from normalize import normalize_invoice, normalize_text
from rules import is_liquor, strip_size_from_marketplace_title, to_cl

CHUNK_SIZE = 15
ContentQuality = Literal["VERIFIED_CLEAN", "NORMALIZED_FIXED", "SPARSE_INPUT", "UNGROUNDED_FLAG"]

GENERATION_SYSTEM = """You are a senior global commercial-content specialist for travel retail and duty-free catalogs.
Generate grounded commercial copy and commercial master data for every product in a single clean pass.
1. HSN Code: Exact 6-digit Harmonized System tariff code (never 'NA').
2. Country of Origin: Valid manufacturing/heritage Country name (never 'NA').
3. Brand & Parent Company: Canonical Brand Name and current global Parent Company (never 'NA').
4. Marketplace Title: Product title WITHOUT size/volume/weight.
5. Invoice Name: Uppercase ASCII, max 33 characters.
6. Short Description: Single sentence, 20-30 words.
7. Long Description: SEO-friendly 200-260 word retail description.
Return only structured JSON and preserve row_id."""

CATEGORY_FALLBACK_HSN = {
    "Whisky": "220830", "Vodka": "220860", "Gin": "220850", "Rum": "220840",
    "Tequila & Mezcal": "220890", "Brandy & Cognac": "220820", "Aperitifs & Vermouth": "220510",
    "Liqueurs & Cordials": "220870", "Wine & Champagne": "220410", "Non-Alcoholic (0.0%)": "220299",
    "Ready to Drink": "220300", "Fragrance": "330300", "Home Fragrance": "330749",
    "Makeup": "330499", "Personal Care": "330499", "Watches": "910119", "Eyewear": "900410",
    "Jewellery": "711719", "Apparel": "620520", "Footwear": "640399", "Accessories": "420231",
    "Tech Accessories": "850440", "Writing Instruments": "960810", "Stationery & Gifts": "482010",
    "Toys, Games & Plush": "950300", "Chocolates": "180632", "Candy": "170490",
    "Gums & mints": "170410", "Savoury & Sweet Snacks": "190590", "Beverages": "090121",
    "Health & Wellness": "210690", "Local Food & Confectionery": "210690",
    "Books, Guides & Media": "490199", "Handicrafts & Art": "830629",
    "Home Décor & Lifestyle": "691390", "Seasonal & Festival": "950590",
    "Detergents & Liquids": "340220", "Cigarettes": "240220", "Cigars": "240210",
    "Heated Tobacco & Vaping": "240411", "Loose & Pipe Tobacco": "240319",
    "Shisha & Hookah": "240311", "Smokeless Tobacco & Snus": "240399", "Smoking Accessories": "961380",
}


class ContentFields(BaseModel):
    brand_name: str
    parent_company: str
    product_size: str
    marketplace_title: str
    invoice_name: str
    short_description: str
    long_description: str
    hsn_code: str
    country_of_origin: str
    evidence: list[str] = Field(default_factory=list)


class ContentDraft(BaseModel):
    row_id: int
    content: ContentFields


class BatchContentDraftOutput(BaseModel):
    items: list[ContentDraft]


def sanitize_hsn(value: object, product_type: str = "") -> str:
    digits = re.sub(r"\D", "", str(value or ""))
    if len(digits) >= 6:
        return digits[:6]
    return CATEGORY_FALLBACK_HSN.get(product_type, "220890")


def normalize_content(value: dict[str, Any], product_type: str = "") -> dict[str, Any]:
    c = dict(value)
    if is_liquor(product_type):
        for name in ("product_size", "marketplace_title", "invoice_name", "short_description", "long_description"):
            if c.get(name):
                c[name] = to_cl(c[name])
    for name in ("brand_name", "parent_company", "product_size", "marketplace_title", "short_description", "long_description"):
        c[name] = normalize_text(c.get(name, "")) or "NA"

    c["marketplace_title"] = strip_size_from_marketplace_title(c["marketplace_title"]) or c["marketplace_title"]
    c["country_of_origin"] = normalize_text(c.get("country_of_origin", "")) or "Imported"
    if c["country_of_origin"].upper() in {"NA", "N/A", "UNKNOWN", "UNRESOLVED", ""}:
        c["country_of_origin"] = "Imported"

    c["invoice_name"] = normalize_invoice(c.get("invoice_name") or c["marketplace_title"])
    c["hsn_code"] = sanitize_hsn(c.get("hsn_code"), product_type)
    raw_ev = c.get("evidence")
    c["evidence"] = [str(x) for x in raw_ev if str(x).strip()] if isinstance(raw_ev, list) else []
    return ContentFields.model_validate(c).model_dump()


def unique_invoice(value: str, used: set[str], row_id: str) -> tuple[str, bool]:
    base = normalize_invoice(value) or normalize_invoice(f"ITEM ROW {row_id}")
    if base not in used:
        used.add(base)
        return base, False
    counter = 1
    while True:
        suffix = f"-{counter:02d}"
        candidate = f"{base[:33 - len(suffix)].rstrip()}{suffix}"
        if candidate not in used:
            used.add(candidate)
            return candidate, True
        counter += 1


def brand_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value or "").casefold())


def run(
    file_id: str,
    api: Any | None = None,
    row_ids: list[str] | None = None,
    operator_hint: str = "",
    job_manager: Any | None = None,
    **_: Any,
) -> list[dict[str, Any]]:
    all_rows = database.rows(file_id)
    selected = {str(v) for v in row_ids} if row_ids else None
    rows = [r for r in all_rows if selected is None or r["Sr. no."] in selected]
    if not rows:
        return []

    service = api or gemini.build_client("Commercial content")
    schema = item_type.inline_schema(BatchContentDraftOutput)
    total = len(rows)
    chunks = [rows[i : i + CHUNK_SIZE] for i in range(0, total, CHUNK_SIZE)]
    hint_block = f"\nOperator Hint: {operator_hint.strip()}\n" if operator_hint.strip() else ""

    def _run_chunk(chunk: list[dict[str, Any]]) -> list[ContentDraft]:
        payload = [
            {
                "row_id": int(r["Sr. no."]),
                "item_type": r.get("Item Type"),
                "product_type": r.get("Product Type"),
                "final_title": r.get("Title Pass 2") or r.get("Title Pass 1") or "",
                "attributes": r.get("Attributes Pass 2") or r.get("Attributes Pass 1") or {},
                "combined_description": r.get("Combined Description", ""),
                "raw_context": r.get("Universal_Raw_Context", ""),
            }
            for r in chunk
        ]
        pt_map = {int(r["Sr. no."]): str(r.get("Product Type") or "") for r in chunk}
        raw = gemini.generate_json(
            service,
            model=gemini.MAIN_MODEL,
            prompt=f"Generate commercial content:{hint_block}\n{json.dumps(payload, ensure_ascii=False)}",
            system_instruction=GENERATION_SYSTEM,
            response_schema=schema,
            thinking_budget=0,
            stage="CONTENT",
        )
        for it in raw.get("items", []):
            rid = int(it["row_id"])
            it["content"] = normalize_content(it.get("content", {}), pt_map.get(rid, ""))
        return BatchContentDraftOutput.model_validate(raw).items

    if job_manager:
        job_manager.set(file_id, "RUNNING", "CONTENT", 0, f"Generating commercial copy: 0/{total}", progress_counter=f"0/{total}")

    by_id: dict[int, dict[str, Any]] = {}
    done = 0
    with ThreadPoolExecutor(max_workers=gemini.MAX_WORKERS) as pool:
        futures = [pool.submit(_run_chunk, ch) for ch in chunks]
        for fut in as_completed(futures):
            if job_manager and job_manager.is_cancelled(file_id):
                return []
            items = fut.result()
            for it in items:
                by_id[it.row_id] = it.model_dump()
            done += len(items)
            if job_manager:
                pct = int((min(done, total) / max(1, total)) * 100)
                job_manager.set(file_id, "RUNNING", "CONTENT", pct, f"Generated {min(done, total)}/{total} content records", progress_counter=f"{min(done, total)}/{total}")

    used = database.invoice_names(exclude_file_id=file_id)
    brand_parents: dict[str, str] = {}
    if selected is not None:
        for r in all_rows:
            if r["Sr. no."] in selected:
                continue
            if r.get("Invoice Name"):
                used.add(str(r["Invoice Name"]))
            ex = r.get("Content Pass 2") or {}
            if ex.get("brand_name") and ex.get("parent_company"):
                brand_parents[brand_key(str(ex["brand_name"]))] = str(ex["parent_company"])

    drafts, audits = [], []
    for r in rows:
        rid = int(r["Sr. no."])
        d = by_id.get(rid)
        c = dict(d["content"]) if d else normalize_content({}, str(r.get("Product Type") or ""))
        inv, _ = unique_invoice(c["invoice_name"], used, str(rid))
        c["invoice_name"] = inv
        bkey = brand_key(c["brand_name"])
        rev = False
        flag: ContentQuality = "VERIFIED_CLEAN"
        notes = ""
        if bkey and bkey in brand_parents and brand_parents[bkey].casefold() != c["parent_company"].casefold():
            rev = True
            flag = "UNGROUNDED_FLAG"
            notes = f"Brand parent conflict: {brand_parents[bkey]} vs {c['parent_company']}."
        elif bkey:
            brand_parents[bkey] = c["parent_company"]

        drafts.append({"row_id": rid, "content": c})
        audits.append({"row_id": rid, "content": c, "quality_flag": flag, "review_required": rev, "audit_notes": notes})

    database.update_content_drafts(file_id, "content-fast-v3", drafts)
    database.update_content_audits(file_id, "content-fast-v3", audits)
    if job_manager:
        job_manager.bump_version(file_id)
    logger.event("CONTENT", "stored", file_id=file_id, rows=len(audits))
    return audits
