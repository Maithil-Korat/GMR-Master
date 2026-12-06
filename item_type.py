from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Literal

from pydantic import BaseModel, Field

import database
import gemini
from normalize import normalize_item_type

ItemType = Literal["Saleable", "Non-Saleable"]
CHUNK_SIZE = 50

PATTERNS = (
    re.compile(r"\bTESTER\b", re.IGNORECASE),
    re.compile(r"\bTSTR(?:_|\b)", re.IGNORECASE),
    re.compile(r"\bTST(?:_|\b)", re.IGNORECASE),
    re.compile(r"\bGWP(?:_|\b)", re.IGNORECASE),
    re.compile(r"\bPWP(?:_|\b)", re.IGNORECASE),
    re.compile(r"\bSAMPLE\b", re.IGNORECASE),
    re.compile(r"\bDUMMY\b", re.IGNORECASE),
    re.compile(r"\bPOSM\b", re.IGNORECASE),
    re.compile(r"\bDISPLAY\b", re.IGNORECASE),
    re.compile(r"\bDEMO\b", re.IGNORECASE),
    re.compile(r"\bNOT\s+FOR\s+SALE\b", re.IGNORECASE),
)

SYSTEM_PROMPT = """You are the GMR Item Type classification reviewer.
Classify every item as exactly 'Saleable' or 'Non-Saleable'.
- Saleable: Commercial products intended for retail sale.
- Non-Saleable: Testers, samples, display/demo units, POSM, promotional gifts (GWP/PWP), dummy items, carry bags, or items explicitly not for sale.
Return only the requested structured schema and preserve every row_id."""


class SingleModelDecision(BaseModel):
    row_id: str
    item_type: ItemType
    evidence: list[str] = Field(default_factory=list)
    confidence_score: float = Field(default=0.95, ge=0.0, le=1.0)
    review_required: bool = False
    decision_notes: str = ""


class BatchItemTypeResponse(BaseModel):
    items: list[SingleModelDecision]


class ItemTypeDecision(BaseModel):
    row_id: str
    item_type: ItemType
    parser_candidate: ItemType | None
    parser_evidence: list[str]
    evidence: list[str]
    confidence_score: float = Field(ge=0.0, le=1.0)
    review_required: bool
    decision_notes: str


def inline_schema(model: type[BaseModel]) -> dict[str, Any]:
    raw = model.model_json_schema()
    defs = raw.pop("$defs", {})

    def _resolve(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                ref_key = node["$ref"].split("/")[-1]
                return _resolve(defs.get(ref_key, {}))
            return {k: _resolve(v) for k, v in node.items() if k not in {"additionalProperties", "$defs", "$schema", "title"}}
        if isinstance(node, list):
            return [_resolve(item) for item in node]
        return node

    return _resolve(raw)


def context(row: dict[str, Any]) -> str:
    values = [row.get("Combined Description", ""), row.get("Secondary Product Description", "")]
    txt = " ".join(str(v or "").strip() for v in values if str(v or "").strip())
    return txt or str(row.get("Universal_Raw_Context", "") or "")


def candidate(row: dict[str, Any]) -> dict[str, Any]:
    value = context(row)
    evidence: list[str] = []
    for pattern in PATTERNS:
        for match in pattern.finditer(value):
            m = match.group(0)
            if m.casefold() not in {item.casefold() for item in evidence}:
                evidence.append(m)
    return {
        "row_id": str(row.get("Sr. no.") or row.get("row_id") or ""),
        "parser_candidate": "Non-Saleable" if evidence else None,
        "parser_evidence": evidence,
    }


def review(row: dict[str, Any], model_result: dict[str, Any]) -> dict[str, Any]:
    model_result = dict(model_result)
    model_result["item_type"] = normalize_item_type(model_result.get("item_type", "Saleable"))
    model = SingleModelDecision.model_validate(model_result)
    sig = candidate(row)
    conflict = sig["parser_candidate"] is not None and sig["parser_candidate"] != model.item_type
    notes = model.decision_notes
    if conflict:
        notes = f"Parser/Gemini conflict ({', '.join(sig['parser_evidence'])}). {notes}".strip()

    return ItemTypeDecision(
        row_id=model.row_id,
        item_type=model.item_type,
        parser_candidate=sig["parser_candidate"],
        parser_evidence=sig["parser_evidence"],
        evidence=model.evidence,
        confidence_score=model.confidence_score,
        review_required=model.review_required or conflict,
        decision_notes=notes,
    ).model_dump()


def classify_file(
    file_id: str,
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

    service = gemini.build_client("Item Type classification")
    schema = inline_schema(BatchItemTypeResponse)
    total = len(rows)
    chunks = [rows[i : i + CHUNK_SIZE] for i in range(0, total, CHUNK_SIZE)]
    hint_block = f"\nOperator Hint: {operator_hint.strip()}\n" if operator_hint.strip() else ""

    def _run_chunk(chunk: list[dict[str, Any]]) -> list[dict[str, Any]]:
        payload = [
            {
                "row_id": str(r["Sr. no."]),
                "parser_signal": candidate(r)["parser_candidate"],
                "text": context(r),
            }
            for r in chunk
        ]
        raw = gemini.generate_json(
            service,
            model=gemini.FAST_MODEL,
            prompt=f"Classify item_type:{hint_block}\n{json.dumps(payload, ensure_ascii=False)}",
            system_instruction=SYSTEM_PROMPT,
            response_schema=schema,
            thinking_budget=0,
            stage="ITEM_TYPE",
        )
        return raw.get("items", [])

    if job_manager:
        job_manager.set(file_id, "RUNNING", "ITEM_TYPE", 0, f"Classifying item types: 0/{total}", progress_counter=f"0/{total}")

    by_id: dict[str, dict[str, Any]] = {}
    done = 0
    with ThreadPoolExecutor(max_workers=gemini.MAX_WORKERS) as pool:
        futures = [pool.submit(_run_chunk, ch) for ch in chunks]
        for fut in as_completed(futures):
            if job_manager and job_manager.is_cancelled(file_id):
                return []
            items = fut.result()
            for it in items:
                by_id[str(it.get("row_id"))] = it
            done += len(items)
            if job_manager:
                pct = int((min(done, total) / max(1, total)) * 100)
                job_manager.set(file_id, "RUNNING", "ITEM_TYPE", pct, f"Classified {min(done, total)}/{total} item types", progress_counter=f"{min(done, total)}/{total}")

    decisions = [review(r, by_id.get(str(r["Sr. no."]), {"row_id": str(r["Sr. no."]), "item_type": candidate(r)["parser_candidate"] or "Saleable"})) for r in rows]
    database.update_item_types(file_id, decisions)
    if job_manager:
        job_manager.bump_version(file_id)
    return decisions
