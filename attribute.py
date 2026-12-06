from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import attribute_schema
import database
import enrichment
import gemini
import logger

CHUNK_SIZE = 20

GENERATION_SYSTEM = """You are a senior master-data attribute specialist for travel-retail and FMCG products.
Extract and deduce every defined attribute for the supplied Product Type in a single clean pass.
- Format centiliters as NCL (e.g., '70CL', '100CL'), milliliters/grams/mm with a space ('50 ml', '100 g', '42 mm'), percentages with '%', booleans as 'Yes'/'No'.
- Fill every key accurately; use 'NA' ONLY when genuinely unknowable or inapplicable.
Return only structured JSON and preserve row_id."""


def _build_schema(names_list: list[str]) -> dict[str, Any]:
    props = {name: {"type": "string"} for name in names_list}
    return {
        "type": "object",
        "properties": {
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "row_id": {"type": "integer"},
                        "attributes": {"type": "object", "properties": props, "required": names_list},
                    },
                    "required": ["row_id", "attributes"],
                },
            }
        },
        "required": ["items"],
    }


def run(
    file_id: str,
    schema_path: str | Path = "attributes.json",
    api: Any | None = None,
    row_ids: list[str] | None = None,
    operator_hint: str = "",
    job_manager: Any | None = None,
    **_: Any,
) -> list[dict[str, Any]]:
    schema_map = attribute_schema.load(schema_path)
    all_rows = database.rows(file_id)
    selected = {str(v) for v in row_ids} if row_ids else None
    rows = [r for r in all_rows if selected is None or r["Sr. no."] in selected]
    if not rows:
        return []

    service = api or gemini.build_client("Attribute generation")
    total = len(rows)
    hint_block = f"\nOperator Hint: {operator_hint.strip()}\n" if operator_hint.strip() else ""

    groups: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        groups.setdefault(str(r.get("Product Type") or "Accessories"), []).append(r)

    tasks = []
    for cat, cat_rows in groups.items():
        cat_names = attribute_schema.names(schema_map, cat) if cat in schema_map else ["Brand", "Product_Name", "Key_Features"]
        cat_descs = attribute_schema.descriptions(schema_map, cat) if cat in schema_map else {k: k for k in cat_names}
        schema = _build_schema(cat_names)
        for i in range(0, len(cat_rows), CHUNK_SIZE):
            tasks.append((cat, cat_names, cat_descs, schema, cat_rows[i : i + CHUNK_SIZE]))

    def _exec(task: Any) -> list[tuple[int, dict[str, str], str, bool, str]]:
        cat, cat_names, cat_descs, schema, chunk = task
        payload = [
            {
                "row_id": int(r["Sr. no."]),
                "final_title": r.get("Title Pass 2") or r.get("Title Pass 1") or "",
                "combined_description": r.get("Combined Description", ""),
                "raw_context": r.get("Universal_Raw_Context", ""),
            }
            for r in chunk
        ]
        prompt = (
            f"Product Type: {cat}\nSchema Definitions:\n{json.dumps(cat_descs, ensure_ascii=False)}"
            f"{hint_block}\nExtract attributes:\n{json.dumps(payload, ensure_ascii=False)}"
        )
        raw = gemini.generate_json(
            service,
            model=gemini.MAIN_MODEL,
            prompt=prompt,
            system_instruction=GENERATION_SYSTEM,
            response_schema=schema,
            thinking_budget=0,
            stage="ATTRIBUTES",
        )
        out = []
        for item in raw.get("items", []):
            rid = int(item["row_id"])
            norm, flag, rev, notes = enrichment.audit_attributes_deterministic(item.get("attributes") or {}, cat_names, cat)
            out.append((rid, norm, flag, rev, notes))
        return out

    if job_manager:
        job_manager.set(file_id, "RUNNING", "ATTRIBUTES", 0, f"Extracting attributes: 0/{total}", progress_counter=f"0/{total}")

    by_id: dict[int, tuple[dict[str, str], str, bool, str]] = {}
    done = 0
    with ThreadPoolExecutor(max_workers=gemini.MAX_WORKERS) as pool:
        futures = [pool.submit(_exec, t) for t in tasks]
        for fut in as_completed(futures):
            if job_manager and job_manager.is_cancelled(file_id):
                return []
            res = fut.result()
            for rid, norm, flag, rev, notes in res:
                by_id[rid] = (norm, flag, rev, notes)
            done += len(res)
            if job_manager:
                pct = int((min(done, total) / max(1, total)) * 100)
                job_manager.set(file_id, "RUNNING", "ATTRIBUTES", pct, f"Extracted {min(done, total)}/{total} attribute sets", progress_counter=f"{min(done, total)}/{total}")

    drafts, audits = [], []
    for r in rows:
        rid = int(r["Sr. no."])
        cat = str(r.get("Product Type") or "Accessories")
        cat_names = attribute_schema.names(schema_map, cat) if cat in schema_map else ["Brand", "Product_Name", "Key_Features"]
        norm, flag, rev, notes = by_id.get(rid, ({k: "NA" for k in cat_names}, "SPARSE_INPUT", True, "Missing output."))
        drafts.append({"row_id": str(rid), "attributes": norm, "evidence": {k: [] for k in cat_names}})
        audits.append({"row_id": str(rid), "attributes": norm, "quality_flag": flag, "review_required": rev, "audit_notes": notes})

    database.update_attribute_drafts(file_id, "attr-fast-v3", drafts)
    database.update_attribute_audits(file_id, "attr-fast-v3", audits)
    if job_manager:
        job_manager.bump_version(file_id)
    logger.event("ATTRIBUTES", "stored", file_id=file_id, rows=len(audits))
    return audits
