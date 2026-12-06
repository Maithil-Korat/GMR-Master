from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Literal

from pydantic import BaseModel, Field

import database
import gemini
import item_type
import logger
from normalize import normalize_item_type, normalize_product_type
from product_type import MainCategory

CHUNK_SIZE = 50

SYSTEM_PROMPT = """You are the GMR Master Catalog Triage Classifier.
For every product row, classify BOTH in a single pass:
1. item_type:
   - 'Saleable': Commercial retail products intended for sale.
   - 'Non-Saleable': Testers (TESTER/TSTR/TST), samples, blotters, GWP/PWP promotional gifts, display/demo units, POSM, dummy packs, carry bags, or items marked not for sale.
2. product_type:
   - Classify into EXACTLY ONE allowed MainCategory.
   - Apparel includes wearable clothing, belts, ties, hats, caps, scarves, shawls, socks.
   - Accessories includes handbags, backpacks, luggage/trolleys, wallets, cardholders, keychains, travel pouches, eyewear cases, umbrellas.
   - Footwear includes sneakers, sandals, loafers, heels, boots, flip-flops, formal/sports shoes.
   - Writing Instruments includes pens, inks, refills, pen pouches, desk sets.
   - Liqueurs & Cordials includes sweetened/flavored spirits (Baileys, Cointreau, Kahlua).
   - Ready to Drink includes beer, cider, hard seltzers, pre-mixed cocktails.

Return only valid JSON matching the schema and preserve every row_id."""


class SingleTriageItem(BaseModel):
    row_id: int
    item_type: Literal["Saleable", "Non-Saleable"]
    evidence: list[str] = Field(default_factory=list)
    confidence_score: float = Field(default=0.95, ge=0.0, le=1.0)
    review_required: bool = False
    decision_notes: str = ""
    product_type: MainCategory


class BatchTriageResponse(BaseModel):
    items: list[SingleTriageItem]


def run(
    file_id: str,
    api: Any | None = None,
    row_ids: list[str] | None = None,
    operator_hint: str = "",
    job_manager: Any | None = None,
) -> dict[str, int]:
    all_rows = database.rows(file_id)
    selected = {str(r) for r in row_ids} if row_ids else None
    rows = [r for r in all_rows if selected is None or r["Sr. no."] in selected]
    if not rows:
        return {"processed": 0}

    service = api or gemini.build_client("Catalog Triage")
    schema = item_type.inline_schema(BatchTriageResponse)
    total = len(rows)
    chunks = [rows[i : i + CHUNK_SIZE] for i in range(0, total, CHUNK_SIZE)]
    hint_block = f"\nOperator Hint: {operator_hint.strip()}\n" if operator_hint.strip() else ""

    def _run_chunk(chunk: list[dict[str, Any]]) -> list[SingleTriageItem]:
        payload = [
            {
                "row_id": int(r["Sr. no."]),
                "parser_signal": item_type.candidate(r)["parser_candidate"],
                "text": item_type.context(r),
            }
            for r in chunk
        ]
        raw = gemini.generate_json(
            service,
            model=gemini.FAST_MODEL,
            prompt=f"Classify item_type and product_type for each row:{hint_block}\n{json.dumps(payload, ensure_ascii=False)}",
            system_instruction=SYSTEM_PROMPT,
            response_schema=schema,
            thinking_budget=0,
            stage="TRIAGE",
        )
        items = []
        for it in raw.get("items", []):
            it["item_type"] = normalize_item_type(it.get("item_type", "Saleable"))
            it["product_type"] = normalize_product_type(it.get("product_type", "Accessories"))
            items.append(SingleTriageItem.model_validate(it))

        returned = {it.row_id for it in items}
        missing = [r for r in chunk if int(r["Sr. no."]) not in returned]
        if missing and len(chunk) > 1:
            for single in missing:
                items.extend(_run_chunk([single]))
        return items

    if job_manager:
        job_manager.set(file_id, "RUNNING", "TRIAGE", 0, f"Classifying item & product types: 0/{total}", progress_counter=f"0/{total}")

    by_id: dict[int, SingleTriageItem] = {}
    done = 0
    with ThreadPoolExecutor(max_workers=gemini.MAX_WORKERS) as pool:
        futures = [pool.submit(_run_chunk, ch) for ch in chunks]
        for fut in as_completed(futures):
            if job_manager and job_manager.is_cancelled(file_id):
                return {"processed": done}
            res_items = fut.result()
            for item in res_items:
                by_id[item.row_id] = item
            done += len(res_items)
            if job_manager:
                pct = int((min(done, total) / max(1, total)) * 100)
                job_manager.set(
                    file_id, "RUNNING", "TRIAGE", pct,
                    f"Classified {min(done, total)}/{total} products",
                    progress_counter=f"{min(done, total)}/{total}",
                )

    it_decisions = []
    pt_decisions = []
    for r in rows:
        rid = int(r["Sr. no."])
        m = by_id.get(rid)
        if m is None:
            fallback_it = item_type.candidate(r)["parser_candidate"] or "Saleable"
            m = SingleTriageItem(row_id=rid, item_type=fallback_it, product_type="Accessories", review_required=True, decision_notes="Fallback classification.")
        it_decisions.append(
            item_type.review(
                r,
                {
                    "row_id": str(rid),
                    "item_type": m.item_type,
                    "evidence": m.evidence,
                    "confidence_score": m.confidence_score,
                    "review_required": m.review_required,
                    "decision_notes": m.decision_notes,
                },
            )
        )
        pt_decisions.append({"row_id": str(rid), "product_type": m.product_type})

    database.update_item_types(file_id, it_decisions)
    database.update_product_types(file_id, "triage-fast-v3", pt_decisions)
    if job_manager:
        job_manager.bump_version(file_id)
    logger.event("TRIAGE", "stored", file_id=file_id, rows=len(rows), model=gemini.FAST_MODEL)
    return {"processed": len(rows)}
