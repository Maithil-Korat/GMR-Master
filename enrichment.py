from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import attribute_schema
import content as content_mod
import database
import gemini
import logger
from normalize import normalize_attribute, normalize_title
from rules import (
    SHORTHAND_JARGON_RE,
    has_mascara_evidence,
    is_liquor,
    liquor_cl,
    mentions_mascara,
    strip_size_from_marketplace_title,
    to_cl,
)

CHUNK_SIZE = 15

UNIFIED_SYSTEM_PROMPT = """You are a senior global travel-retail master-data specialist.
For every product row, generate in ONE grounded pass:
1. cleaned_title:
   - Consumer-facing Brand ALWAYS first in full (expand initialisms: TF->Tom Ford, MB->Montblanc, BBY->Burberry, VS->Victoria's Secret, B&BW->Bath & Body Works; keep MAC Cosmetics as MAC).
   - Strip internal ERP/warehouse/plating codes (SPa, BkP, SGo, HSHR, REC, FI/CS, WA_, AP_, FB_).
   - Expand abbreviated colors ('Bk'->'Black', 'RdOk'->'Red Ochre') and watch movements ('AU'->'Automatic').
   - Units: Liquor ALWAYS in CL with NO space (70CL, 75CL, 100CL, 6x33CL). Other units use a space (50 ml, 100 g, 42 mm).
   - Place official model/style code cleanly at the very end if present. No marketing fluff ('Luxury', 'Premium').
   - Never write 'Mascara' unless source explicitly says MASCARA, MASC, or MSCR ('MAC' is a brand).
2. attributes:
   - Fill EVERY requested category attribute key using explicit text + authoritative product knowledge.
   - Use 'NA' ONLY when genuinely unknowable or inapplicable. Format *_cl as '70CL', *_ml as '100 ml', percentages with '%', booleans as 'Yes'/'No'.
3. content:
   - brand_name: Canonical consumer brand name.
   - parent_company: Current global corporate owner (e.g., Diageo, Pernod Ricard, LVMH, Richemont, L'Oreal, Estee Lauder). Never 'NA'.
   - product_size: Extracted size/volume/weight (or 'NA' if unsized).
   - marketplace_title: Same product identity as cleaned_title WITHOUT size/volume/weight.
   - invoice_name: Uppercase ASCII <= 33 chars (Brand + Line + Size).
   - short_description: Single polished retail sentence, strictly 20 to 30 words.
   - long_description: Accurate 200 to 260 word SEO retail description covering craftsmanship, notes, or specs.
   - hsn_code: Exact 6-digit Harmonized System tariff code (never 'NA').
   - country_of_origin: Valid manufacturing/heritage country name (never 'NA').

Return only structured JSON matching the schema and preserve row_id."""


def _build_unified_schema(attr_names: list[str]) -> dict[str, Any]:
    attr_props = {name: {"type": "string"} for name in attr_names}
    return {
        "type": "object",
        "properties": {
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "row_id": {"type": "integer"},
                        "cleaned_title": {"type": "string"},
                        "attributes": {
                            "type": "object",
                            "properties": attr_props,
                            "required": attr_names,
                        },
                        "content": {
                            "type": "object",
                            "properties": {
                                "brand_name": {"type": "string"},
                                "parent_company": {"type": "string"},
                                "product_size": {"type": "string"},
                                "marketplace_title": {"type": "string"},
                                "invoice_name": {"type": "string"},
                                "short_description": {"type": "string"},
                                "long_description": {"type": "string"},
                                "hsn_code": {"type": "string"},
                                "country_of_origin": {"type": "string"},
                            },
                            "required": [
                                "brand_name", "parent_company", "product_size",
                                "marketplace_title", "invoice_name", "short_description",
                                "long_description", "hsn_code", "country_of_origin",
                            ],
                        },
                    },
                    "required": ["row_id", "cleaned_title", "attributes", "content"],
                },
            }
        },
        "required": ["items"],
    }


def audit_title_deterministic(row: dict[str, Any], raw_title: str) -> tuple[str, str, bool, str]:
    pt = str(row.get("Product Type") or "")
    cleaned = normalize_title(liquor_cl(raw_title, pt))
    notes: list[str] = []
    review = False
    flag = "VERIFIED_CLEAN"

    if cleaned != normalize_title(raw_title):
        flag = "NORMALIZED_FIXED"

    if not cleaned or cleaned.upper() in {"NA", "N/A"}:
        return "NA", "SPARSE_INPUT", True, "Empty or sparse product description."

    first_token = cleaned.split()[0] if cleaned.split() else ""
    if len(first_token) == 2 and first_token.isupper() and first_token not in {"LG", "HP", "3M", "SK"}:
        review = True
        flag = "UNGROUNDED_FLAG"
        notes.append(f"Possible unexpanded 2-letter brand initialism '{first_token}'.")

    if SHORTHAND_JARGON_RE.search(cleaned):
        cleaned = normalize_title(SHORTHAND_JARGON_RE.sub("", cleaned))
        flag = "NORMALIZED_FIXED"
        notes.append("Stripped internal shorthand token.")

    if mentions_mascara(cleaned) and not has_mascara_evidence(row):
        review = True
        flag = "UNGROUNDED_FLAG"
        notes.append("Title mentions Mascara without MASCARA/MASC/MSCR in source (MAC is a brand).")

    return cleaned, flag, review, " ".join(notes).strip()


def audit_attributes_deterministic(
    raw_attrs: dict[str, Any], attr_names: list[str], category: str
) -> tuple[dict[str, str], str, bool, str]:
    normalized: dict[str, str] = {}
    na_count = 0
    for name in attr_names:
        val = normalize_attribute(name, raw_attrs.get(name, "NA"))
        if is_liquor(category):
            val = to_cl(val)
        if val.casefold() in {"yes", "true"}:
            val = "Yes"
        elif val.casefold() in {"no", "false"}:
            val = "No"
        if val == "NA":
            na_count += 1
        normalized[name] = val

    review = len(attr_names) > 0 and na_count == len(attr_names)
    flag = "SPARSE_INPUT" if review else "VERIFIED_CLEAN"
    notes = "All category attributes resolved to NA; verify sparse input." if review else ""
    return normalized, flag, review, notes


def run(
    file_id: str,
    schema_path: str | Path = "attributes.json",
    api: Any | None = None,
    row_ids: list[str] | None = None,
    operator_hint: str = "",
    job_manager: Any | None = None,
) -> dict[str, int]:
    schema_map = attribute_schema.load(schema_path)
    all_rows = database.rows(file_id)
    selected = {str(v) for v in row_ids} if row_ids else None
    rows = [r for r in all_rows if selected is None or r["Sr. no."] in selected]
    if not rows:
        return {"processed": 0}

    missing_pt = [r["Sr. no."] for r in rows if not r.get("Product Type")]
    if missing_pt:
        raise RuntimeError(f"Product Type is required before enrichment (run Triage first): {missing_pt[:10]}")

    service = api or gemini.build_client("Unified Enrichment")
    total = len(rows)
    hint_block = f"\nOperator Override Hint (MUST FOLLOW): {operator_hint.strip()}\n" if operator_hint.strip() else ""

    groups: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        groups.setdefault(str(r["Product Type"]), []).append(r)

    tasks: list[tuple[str, list[str], dict[str, str], dict[str, Any], list[dict[str, Any]]]] = []
    for pt, pt_rows in groups.items():
        if pt in schema_map:
            cat_names = attribute_schema.names(schema_map, pt)
            cat_descs = attribute_schema.descriptions(schema_map, pt)
        else:
            cat_names = ["Brand", "Product_Name", "Key_Features"]
            cat_descs = {k: k for k in cat_names}
        schema = _build_unified_schema(cat_names)
        for i in range(0, len(pt_rows), CHUNK_SIZE):
            tasks.append((pt, cat_names, cat_descs, schema, pt_rows[i : i + CHUNK_SIZE]))

    def _process_task(task: tuple[str, list[str], dict[str, str], dict[str, Any], list[dict[str, Any]]]) -> list[dict[str, Any]]:
        pt, cat_names, cat_descs, schema, chunk = task
        payload = [
            {
                "row_id": int(r["Sr. no."]),
                "item_type": r.get("Item Type", "Saleable"),
                "combined_description": r.get("Combined Description", ""),
                "secondary_description": r.get("Secondary Product Description", ""),
                "raw_context": r.get("Universal_Raw_Context", ""),
            }
            for r in chunk
        ]
        prompt = (
            f"Product Type: {pt}\n"
            f"Category Attribute Schema Definitions:\n{json.dumps(cat_descs, ensure_ascii=False)}\n"
            f"{hint_block}\n"
            f"Generate title, attributes, and commercial content for these {len(chunk)} rows:\n"
            f"{json.dumps(payload, ensure_ascii=False)}"
        )
        raw = gemini.generate_json(
            service,
            model=gemini.MAIN_MODEL,
            prompt=prompt,
            system_instruction=UNIFIED_SYSTEM_PROMPT,
            response_schema=schema,
            thinking_budget=0,
            stage="ENRICH",
        )
        items = list(raw.get("items", []))
        returned = {int(it["row_id"]) for it in items if "row_id" in it}
        missing = [r for r in chunk if int(r["Sr. no."]) not in returned]
        if missing and len(chunk) > 1:
            for single in missing:
                items.extend(_process_task((pt, cat_names, cat_descs, schema, [single])))
        return items

    if job_manager:
        job_manager.set(file_id, "RUNNING", "ENRICH", 0, f"Enriching titles, attributes & copy: 0/{total}", progress_counter=f"0/{total}")

    generated: dict[int, dict[str, Any]] = {}
    done = 0
    with ThreadPoolExecutor(max_workers=gemini.MAX_WORKERS) as pool:
        futures = [pool.submit(_process_task, t) for t in tasks]
        for fut in as_completed(futures):
            if job_manager and job_manager.is_cancelled(file_id):
                return {"processed": done}
            chunk_items = fut.result()
            for it in chunk_items:
                generated[int(it["row_id"])] = it
            done += len(chunk_items)
            if job_manager:
                pct = int((min(done, total) / max(1, total)) * 100)
                job_manager.set(
                    file_id, "RUNNING", "ENRICH", pct,
                    f"Enriched {min(done, total)}/{total} products",
                    progress_counter=f"{min(done, total)}/{total}",
                )

    title_drafts, title_audits = [], []
    attr_drafts, attr_audits = [], []
    content_drafts, content_audits = [], []

    used_invoices = database.invoice_names(exclude_file_id=file_id)
    brand_parents: dict[str, str] = {}
    brand_canonical_spelling: dict[str, str] = {}

    if selected is not None:
        for r in all_rows:
            if r["Sr. no."] in selected:
                continue
            if r.get("Invoice Name"):
                used_invoices.add(str(r["Invoice Name"]))
            existing_c = r.get("Content Pass 2") or {}
            if existing_c.get("brand_name") and existing_c.get("parent_company"):
                bk = content_mod.brand_key(str(existing_c["brand_name"]))
                brand_parents[bk] = str(existing_c["parent_company"])
                brand_canonical_spelling[bk] = str(existing_c["brand_name"])

    for r in rows:
        rid = int(r["Sr. no."])
        item = generated.get(rid) or {"cleaned_title": r.get("Combined Description", "NA"), "attributes": {}, "content": {}}
        pt = str(r.get("Product Type") or "")
        cat_names = attribute_schema.names(schema_map, pt) if pt in schema_map else ["Brand", "Product_Name", "Key_Features"]

        final_title, t_flag, t_rev, t_notes = audit_title_deterministic(r, item.get("cleaned_title", ""))
        title_drafts.append({"row_id": rid, "cleaned_title": final_title, "quality_flag": "CLEAN", "evidence": []})
        title_audits.append({
            "row_id": rid,
            "refined_title": final_title,
            "refinement_flag": t_flag,
            "review_required": t_rev,
            "audit_notes": t_notes,
        })

        norm_attrs, a_flag, a_rev, a_notes = audit_attributes_deterministic(item.get("attributes") or {}, cat_names, pt)
        empty_ev = {k: [] for k in cat_names}
        attr_drafts.append({"row_id": str(rid), "attributes": norm_attrs, "evidence": empty_ev})
        attr_audits.append({
            "row_id": str(rid),
            "attributes": norm_attrs,
            "quality_flag": a_flag,
            "review_required": a_rev,
            "audit_notes": a_notes,
        })

        norm_c = content_mod.normalize_content(item.get("content") or {}, pt)
        norm_c["marketplace_title"] = strip_size_from_marketplace_title(norm_c["marketplace_title"] or final_title) or final_title
        invoice, _ = content_mod.unique_invoice(norm_c["invoice_name"], used_invoices, str(rid))
        norm_c["invoice_name"] = invoice

        c_flag = "VERIFIED_CLEAN"
        c_rev = False
        c_notes: list[str] = []

        bk = content_mod.brand_key(norm_c["brand_name"])
        if bk:
            if bk in brand_canonical_spelling:
                norm_c["brand_name"] = brand_canonical_spelling[bk]
            else:
                brand_canonical_spelling[bk] = norm_c["brand_name"]

            if bk in brand_parents and brand_parents[bk].casefold() != norm_c["parent_company"].casefold():
                c_rev = True
                c_flag = "UNGROUNDED_FLAG"
                c_notes.append(f"Parent company conflict for {norm_c['brand_name']}: '{brand_parents[bk]}' vs '{norm_c['parent_company']}'.")
            else:
                brand_parents[bk] = norm_c["parent_company"]

        content_drafts.append({"row_id": rid, "content": norm_c})
        content_audits.append({
            "row_id": rid,
            "content": norm_c,
            "quality_flag": c_flag,
            "review_required": c_rev,
            "audit_notes": " ".join(c_notes).strip(),
        })

    batch_tag = "unified-enrich-v3"
    database.update_title_drafts(file_id, batch_tag, title_drafts)
    database.update_title_audits(file_id, batch_tag, title_audits)
    database.update_attribute_drafts(file_id, batch_tag, attr_drafts)
    database.update_attribute_audits(file_id, batch_tag, attr_audits)
    database.update_content_drafts(file_id, batch_tag, content_drafts)
    database.update_content_audits(file_id, batch_tag, content_audits)

    if job_manager:
        job_manager.bump_version(file_id)
    logger.event("ENRICH", "stored", file_id=file_id, rows=len(rows), model=gemini.MAIN_MODEL)
    return {"processed": len(rows)}
