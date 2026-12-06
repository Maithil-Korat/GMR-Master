from __future__ import annotations

import re
import threading
from pathlib import Path
from typing import Any, Literal

import pandas as pd

import database
import logger
from normalize import normalize_title

AllocationSource = Literal[
    "MASTER_REUSE",
    "INTRA_FILE_REUSE",
    "NEW_ALLOCATION",
    "BLOCKED_UNMAPPED_TAXONOMY",
]

MASTER_TITLE_COL = "Product Name(Cleaned Title)"
MASTER_ITEM_COL = "Generated Item Number"

_CACHE_LOCK = threading.Lock()
_MASTER_CACHE: dict[str, tuple[int, pd.DataFrame, dict[str, int], dict[str, str]]] = {}


def normalize_key(title: str) -> str:
    clean = normalize_title(title).casefold()
    clean = re.sub(r"[^\w\s%./+-]", "", clean)
    return re.sub(r"\s+", " ", clean).strip()


def _load_master_cached(path: str | Path) -> tuple[pd.DataFrame, dict[str, int], dict[str, str]]:
    p = Path(path).resolve()
    key = str(p)
    if not p.exists():
        empty = pd.DataFrame(columns=[MASTER_TITLE_COL, MASTER_ITEM_COL])
        return empty, {}, {}

    mtime_ns = p.stat().st_mtime_ns
    with _CACHE_LOCK:
        cached = _MASTER_CACHE.get(key)
        if cached and cached[0] == mtime_ns:
            return cached[1].copy(), dict(cached[2]), dict(cached[3])

    df = pd.read_excel(p, dtype=str, engine="openpyxl") if p.suffix.lower() in {".xlsx", ".xls", ".xlsb"} else pd.read_csv(p, dtype=str)
    df.columns = df.columns.str.strip()

    counters: dict[str, int] = {}
    title_map: dict[str, str] = {}
    for _, row in df.iterrows():
        raw_no = str(row.get(MASTER_ITEM_COL, "") or "").strip()
        if not raw_no or raw_no == "nan":
            continue
        item_no = raw_no.zfill(10)
        if len(item_no) != 10:
            continue
        base_code = item_no[:4]
        try:
            seq = int(item_no[4:])
            counters[base_code] = max(counters.get(base_code, 0), seq)
        except ValueError:
            continue
        t = str(row.get(MASTER_TITLE_COL, "") or "").strip()
        if t and t != "nan":
            nk = normalize_key(t)
            if nk:
                title_map[nk] = item_no

    with _CACHE_LOCK:
        _MASTER_CACHE[key] = (mtime_ns, df, counters, title_map)
    return df.copy(), dict(counters), dict(title_map)


def assign_unicodes(
    file_id: str,
    check_master: bool = False,
    master_path: str = "master_latest.xlsx",
    job_manager: Any | None = None,
) -> list[dict[str, Any]]:
    rows = database.rows(file_id)
    if not rows:
        return []

    logger.event("UNICODE", "start", file_id=file_id, rows=len(rows), check_master=check_master)
    database.rollback_item_numbers(file_id)

    _, counters, master_title_map = _load_master_cached(master_path)
    db_counters = database.get_max_sequences()
    for code, seq in db_counters.items():
        counters[code] = max(counters.get(code, 0), seq)

    if not check_master:
        master_title_map = {}

    intra_file_map: dict[str, str] = {}
    allocations: list[dict[str, Any]] = []

    for row in rows:
        row_id = str(row["Sr. no."])
        title = str(row.get("Title Pass 2") or row.get("Title Pass 1") or "").strip()
        base_code = str(row.get("2 Digit Base Code") or "").strip()
        norm_key = normalize_key(title)

        if not base_code or base_code == "UNMAPPED" or len(base_code) != 4:
            allocations.append({
                "row_id": row_id,
                "item_number": "BLOCKED",
                "item_number_source": "BLOCKED_UNMAPPED_TAXONOMY",
                "matched_master_title": "",
            })
            continue

        if norm_key and norm_key in master_title_map:
            matched = master_title_map[norm_key]
            intra_file_map[norm_key] = matched
            allocations.append({
                "row_id": row_id,
                "item_number": matched,
                "item_number_source": "MASTER_REUSE",
                "matched_master_title": title,
            })
            continue

        if check_master and norm_key and norm_key in intra_file_map:
            allocations.append({
                "row_id": row_id,
                "item_number": intra_file_map[norm_key],
                "item_number_source": "INTRA_FILE_REUSE",
                "matched_master_title": title,
            })
            continue

        seq = counters.get(base_code, 0) + 1
        counters[base_code] = seq
        new_item_no = f"{base_code}{seq:06d}"
        if norm_key:
            intra_file_map[norm_key] = new_item_no

        allocations.append({
            "row_id": row_id,
            "item_number": new_item_no,
            "item_number_source": "NEW_ALLOCATION",
            "matched_master_title": title,
        })

    persist_allocations(file_id, allocations, master_path)
    if job_manager:
        job_manager.bump_version(file_id)
    logger.event("UNICODE", "complete", file_id=file_id, allocated=len(allocations))
    return allocations


def persist_allocations(
    file_id: str,
    allocations: list[dict[str, Any]],
    master_path: str = "master_latest.xlsx",
) -> None:
    non_blocked = [a for a in allocations if a["item_number"] not in ("", "BLOCKED")]
    newly_minted = [a for a in non_blocked if a["item_number_source"] == "NEW_ALLOCATION"]

    if newly_minted:
        master_df, counters, title_map = _load_master_cached(master_path)
        new_df = pd.DataFrame({
            MASTER_TITLE_COL: [a.get("matched_master_title", "") for a in newly_minted],
            MASTER_ITEM_COL: [a["item_number"] for a in newly_minted],
        })
        combined = pd.concat([master_df, new_df], ignore_index=True)
        p = Path(master_path).resolve()
        combined.to_excel(p, index=False, engine="openpyxl")
        for a in newly_minted:
            code = a["item_number"][:4]
            counters[code] = max(counters.get(code, 0), int(a["item_number"][4:]))
            nk = normalize_key(a.get("matched_master_title", ""))
            if nk:
                title_map[nk] = a["item_number"]
        with _CACHE_LOCK:
            _MASTER_CACHE[str(p)] = (p.stat().st_mtime_ns, combined, counters, title_map)

    database.update_item_numbers(
        file_id,
        allocations,
        [
            {
                "item_number": a["item_number"],
                "normalized_title": normalize_key(a.get("matched_master_title", "")),
                "original_title": a.get("matched_master_title", ""),
                "base_code_2digit": a["item_number"][:4],
                "level1": "",
                "level2": "",
            }
            for a in non_blocked
        ],
    )


def rollback(file_id: str) -> None:
    database.rollback_item_numbers(file_id)
    logger.event("UNICODE", "rollback_complete", file_id=file_id)
