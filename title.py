from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from pydantic import BaseModel, Field

import database
import enrichment
import gemini
import item_type
import logger

CHUNK_SIZE = 20

GENERATION_SYSTEM = """You are a senior global product-data specialist for travel retail and multi-brand catalogs.
Generate one grounded Cleaned Title for every row in a single pass.
1. Brand ALWAYS first in full (expand TF->Tom Ford, MB->Montblanc, BBY->Burberry, VS->Victoria's Secret, B&BW->Bath & Body Works; keep MAC as MAC).
2. Strip internal ERP/warehouse/plating codes (SPa, BkP, SGo, HSHR, REC, FI/CS, WA_, AP_, FB_).
3. Expand color abbreviations ('Bk'->'Black') and watch movements ('AU'->'Automatic').
4. Liquor volumes ALWAYS in CL with NO space (70CL, 75CL, 100CL, 6x33CL). Other units use a space (50 ml, 100 g, 42 mm).
5. Place official style/model codes at the very end. Never write 'Mascara' unless source explicitly says MASCARA/MASC/MSCR.
Return only structured JSON and preserve row_id."""


class TitleDraft(BaseModel):
    row_id: int
    cleaned_title: str
    evidence: list[str] = Field(default_factory=list)


class BatchTitleDraftOutput(BaseModel):
    results: list[TitleDraft]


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

    service = api or gemini.build_client("Title generation")
    schema = item_type.inline_schema(BatchTitleDraftOutput)
    total = len(rows)
    chunks = [rows[i : i + CHUNK_SIZE] for i in range(0, total, CHUNK_SIZE)]
    hint_block = f"\nOperator Hint: {operator_hint.strip()}\n" if operator_hint.strip() else ""

    def _run_chunk(chunk: list[dict[str, Any]]) -> list[TitleDraft]:
        payload = [
            {
                "row_id": int(r["Sr. no."]),
                "item_type": r.get("Item Type"),
                "product_type": r.get("Product Type"),
                "combined_description": r.get("Combined Description", ""),
                "secondary_product_description": r.get("Secondary Product Description", ""),
            }
            for r in chunk
        ]
        raw = gemini.generate_json(
            service,
            model=gemini.MAIN_MODEL,
            prompt=f"Generate cleaned retail titles:{hint_block}\n{json.dumps(payload, ensure_ascii=False)}",
            system_instruction=GENERATION_SYSTEM,
            response_schema=schema,
            thinking_budget=0,
            stage="TITLE",
        )
        return BatchTitleDraftOutput.model_validate(raw).results

    if job_manager:
        job_manager.set(file_id, "RUNNING", "TITLE", 0, f"Generating titles: 0/{total}", progress_counter=f"0/{total}")

    by_id: dict[int, TitleDraft] = {}
    done = 0
    with ThreadPoolExecutor(max_workers=gemini.MAX_WORKERS) as pool:
        futures = [pool.submit(_run_chunk, ch) for ch in chunks]
        for fut in as_completed(futures):
            if job_manager and job_manager.is_cancelled(file_id):
                return []
            res = fut.result()
            for it in res:
                by_id[it.row_id] = it
            done += len(res)
            if job_manager:
                pct = int((min(done, total) / max(1, total)) * 100)
                job_manager.set(file_id, "RUNNING", "TITLE", pct, f"Generated {min(done, total)}/{total} titles", progress_counter=f"{min(done, total)}/{total}")

    drafts, audits = [], []
    for r in rows:
        rid = int(r["Sr. no."])
        d = by_id.get(rid)
        raw_t = d.cleaned_title if d else r.get("Combined Description", "NA")
        final_t, flag, rev, notes = enrichment.audit_title_deterministic(r, raw_t)
        drafts.append({"row_id": rid, "cleaned_title": final_t, "quality_flag": "CLEAN", "evidence": d.evidence if d else []})
        audits.append({"row_id": rid, "refined_title": final_t, "refinement_flag": flag, "review_required": rev, "audit_notes": notes})

    database.update_title_drafts(file_id, "title-fast-v3", drafts)
    database.update_title_audits(file_id, "title-fast-v3", audits)
    if job_manager:
        job_manager.bump_version(file_id)
    logger.event("TITLE", "stored", file_id=file_id, rows=len(audits))
    return audits
