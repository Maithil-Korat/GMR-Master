from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Literal

from pydantic import BaseModel

import database
import gemini
import item_type
import logger
from normalize import normalize_product_type

MainCategory = Literal[
    "Whisky", "Vodka", "Gin", "Rum", "Tequila & Mezcal", "Brandy & Cognac", "Aperitifs & Vermouth",
    "Liqueurs & Cordials", "Wine & Champagne", "Non-Alcoholic (0.0%)", "Ready to Drink", "Tech Accessories",
    "Accessories", "Apparel", "Personal Care", "Fragrance", "Beverages", "Books, Guides & Media", "Candy",
    "Chocolates", "Cigarettes", "Cigars", "Detergents & Liquids", "Eyewear", "Gums & mints",
    "Handicrafts & Art", "Health & Wellness", "Savoury & Sweet Snacks", "Heated Tobacco & Vaping",
    "Home Fragrance", "Home Décor & Lifestyle", "Jewellery", "Local Food & Confectionery", "Loose & Pipe Tobacco",
    "Makeup", "Seasonal & Festival", "Shisha & Hookah", "Smokeless Tobacco & Snus", "Smoking Accessories",
    "Stationery & Gifts", "Toys, Games & Plush", "Watches", "Writing Instruments", "Footwear",
]

CHUNK_SIZE = 50

SYSTEM_PROMPT = """You are an expert master-data taxonomist for retail, luxury, duty-free, and FMCG products.
Classify each item into EXACTLY ONE allowed product_type based on the product-facing context.
- Apparel: Wearable clothing, Belts, Ties, Hats, Caps, Scarves, Shawls, Socks, Outerwear.
- Accessories: Handbags, Backpacks, Luggage/Trolleys, Wallets, Cardholders, Keychains, Travel Pouches, Umbrellas.
- Footwear: Sneakers, Sandals, Loafers, Heels, Boots, Flip-Flops, Formal/Sports Shoes.
- Writing Instruments: Pens, Inks, Cartridges, Refills, Pen Pouches, Desk Sets.
- Liqueurs & Cordials: Sweetened/flavored spirit beverages (Baileys, Cointreau, Kahlua).
- Ready to Drink: Beer, cider, hard seltzers, pre-mixed cocktails.
Return only the requested structured schema and preserve every row_id."""


class SingleProductClassification(BaseModel):
    row_id: int
    product_type: MainCategory


class BatchClassificationResponse(BaseModel):
    items: list[SingleProductClassification]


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

    service = gemini.build_client("Product Type classification")
    schema = item_type.inline_schema(BatchClassificationResponse)
    total = len(rows)
    chunks = [rows[i : i + CHUNK_SIZE] for i in range(0, total, CHUNK_SIZE)]
    hint_block = f"\nOperator Hint: {operator_hint.strip()}\n" if operator_hint.strip() else ""

    def _run_chunk(chunk: list[dict[str, Any]]) -> list[SingleProductClassification]:
        payload = [
            {
                "row_id": int(r["Sr. no."]),
                "item_type": r.get("Item Type", "Saleable"),
                "text": item_type.context(r),
            }
            for r in chunk
        ]
        raw = gemini.generate_json(
            service,
            model=gemini.FAST_MODEL,
            prompt=f"Classify product_type:{hint_block}\n{json.dumps(payload, ensure_ascii=False)}",
            system_instruction=SYSTEM_PROMPT,
            response_schema=schema,
            thinking_budget=0,
            stage="PRODUCT_TYPE",
        )
        for it in raw.get("items", []):
            it["product_type"] = normalize_product_type(it.get("product_type"))
        return BatchClassificationResponse.model_validate(raw).items

    if job_manager:
        job_manager.set(file_id, "RUNNING", "PRODUCT_TYPE", 0, f"Classifying product types: 0/{total}", progress_counter=f"0/{total}")

    classifications: dict[int, str] = {}
    done = 0
    with ThreadPoolExecutor(max_workers=gemini.MAX_WORKERS) as pool:
        futures = [pool.submit(_run_chunk, ch) for ch in chunks]
        for fut in as_completed(futures):
            if job_manager and job_manager.is_cancelled(file_id):
                return []
            items = fut.result()
            for item in items:
                classifications[item.row_id] = item.product_type
            done += len(items)
            if job_manager:
                pct = int((min(done, total) / max(1, total)) * 100)
                job_manager.set(file_id, "RUNNING", "PRODUCT_TYPE", pct, f"Classified {min(done, total)}/{total} product types", progress_counter=f"{min(done, total)}/{total}")

    decisions = [{"row_id": str(r["Sr. no."]), "product_type": classifications.get(int(r["Sr. no."]), "Accessories")} for r in rows]
    database.update_product_types(file_id, "direct-fast-v3", decisions)
    if job_manager:
        job_manager.bump_version(file_id)
    logger.event("PRODUCT_TYPE", "stored", file_id=file_id, rows=len(decisions))
    return decisions
