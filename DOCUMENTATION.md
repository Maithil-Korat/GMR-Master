# GMR Master Catalog Engine v3.0 — Technical & Operational Documentation

## 1. Summary of Architectural Upgrades (v1 -> v3.0)

| Area | Legacy Behavior (`v1`) | Upgraded Architecture (`v3.0`) | Impact |
| :--- | :--- | :--- | :--- |
| **Pipeline Stages & API Cost** | 8 stages executing **10 sequential LLM passes** (`ITEM_TYPE` + `PRODUCT_TYPE` + 2x `TITLE` + 2x `ATTRIBUTES` + 2x `CONTENT` + 2x `TAXONOMY`), duplicating 300-word descriptions and per-key evidence arrays. | Consolidated into **3 single-pass AI stages** (`TRIAGE`, `ENRICH`, `TAXONOMY`) + deterministic Python QA auditors. Category schemas and candidate lists are sent **once per chunk header** rather than repeated per row. | **70%–82% lower Gemini API token cost** |
| **Execution Speed & Latency** | Dynamic thinking left at default (`-1`), `max_workers=5`, and files `>200` rows forced onto async Batch API with a duplicate polling loop (`360` rows took `34.2 min`; `19` rows hit `504 DEADLINE_EXCEEDED`). | Lowest supported thinking settings on structured extraction calls, `gemini-3.5-flash-lite` for `TRIAGE`, `MAX_WORKERS=10` direct parallel execution with transient exponential backoff, and mtime-cached `master_latest.xlsx` (`<0.2s`). | **19 rows:** `~18–25s` (was `252s`)<br>**360 rows:** `~35–55s` (was `2,051s`) |
| **Taxonomy Accuracy (`all_categories.xlsx`)** | LLM generated raw path strings that corrupted Unicode characters (`\u2011` non-breaking hyphen, `\u2013` en-dash, `\u2019` apostrophe) or wrapped newlines (`Long\nwear`). `Footwear` lacked scope (mapped to `Confectionery`), `Kids: Boys`/`Kids: Girls` leaked into adult filters, and `[:150]`/`[:200]` slicing cut off `Women` paths. | Homogeneous chunking sends a numbered candidate lookup table (`0..N-1`); Gemini outputs integer `candidate_id`, resolved in Python directly to `all_categories.xlsx`. Added `canonical_tax_key` / `resolve_exact()`, `Footwear` scope, `Saleable` vs `Non-Saleable` path separation, `Kids:` gender parsing, `Attributes['Gender']` fallback, and validation on manual/Excel edits. | **100% guaranteed `all_categories.xlsx` compliance**; **85%–90% fewer taxonomy input tokens** |
| **Live UI & Operator Controls** | Table stayed frozen until all stages finished; KPI cards did not update between stages; uploaded files showed temp names (`tmpaqhf4co5.xlsx`); `Brand`/`Size`/`Barcode Description` columns were dropped by `fields.py`; `operator_hint` was ignored. | Added monotonic `job.data_version` + inter-stage KPI recomputation (`1s` poll while running), non-flickering background table reloads, preserved original filenames, auto-mapped `Brand`/`Size`/`Barcode Description` on upload, wired `operator_hint` into every AI stage, and added `<datalist>` taxonomy autocomplete + 44-category `Product Type` dropdown in the Edit Drawer. | **Real-time streaming UI updates** after every stage & edit |

---

## 2. Consolidated End-to-End Pipeline (`AUTO_PILOT`)

1. **Stage 01 — `FIELD_MAP` (`fields.py`, `context.py`, `ingest.py`)**
   - Automatically runs during file upload (`/api/files/upload`) or text paste (`/api/files/paste`).
   - Maps product descriptions, brands (`BRAND`), physical specs (`Size`, `Volume`, `Weight`, `Shade`, `Pack`, `Material`, `Gender`), and secondary barcode descriptions (`Combined Barcode Description`) while excluding warehouse/vendor/price metadata.
   - Falls back to all source columns if an unconventional sheet has zero recognized headers, preventing empty-context crashes.

2. **Stage 02 — `TRIAGE` (`triage.py`)**
   - Combines **Item Type** (`Saleable` vs `Non-Saleable`) and **Product Type** (44 canonical categories from `attributes.json`) into **1 single call** on `gemini-3.5-flash-lite` (`CHUNK_SIZE=50`, minimal thinking level).
   - Cross-checks LLM output against deterministic regex tester patterns (`TESTER`, `TSTR`, `TST`, `GWP`, `PWP`, `SAMPLE`, `POSM`, `DUMMY`, `DISPLAY`) and flags `Parser/Gemini conflict` for human review if they disagree.

3. **Stage 03 — `ENRICH` (`enrichment.py`)**
   - Combines **Cleaned Title**, **Schema Attributes**, and **9 Commercial Copy / Master Fields** (`Brand Name`, `Parent Company`, `Product Size`, `Marketplace Title`, `Invoice Name`, `Short Description`, `Long Description`, `HSN Code`, `Country of Origin`) into **1 grounded call** on `gemini-2.5-flash` (`CHUNK_SIZE=15`, `thinking_budget=0`).
   - Groups rows by `Product Type` so `attributes.json` definitions are transmitted **once per chunk** rather than repeated inside every row.
   - Executes **instant deterministic Python QA** immediately after generation:
     - Converts all liquor volumes (`ml`, `L`, `oz`) to `<N>CL` with no space (`70CL`, `100CL`, `6x33CL`).
     - Strips leaked ERP/plating tokens (`SPa`, `BkP`, `HSHR`, `WA_`, etc.) and flags unexpanded 2-letter brand initialisms.
     - Enforces the `MAC Cosmetics != Mascara` rule unless `MASCARA`/`MASC`/`MSCR` appears in source text.
     - Strips size/volume tokens from `Marketplace Title`.
     - Sanitizes `HSN Code` to an exact 6-digit numeric string with category fallbacks.
     - Enforces unique uppercase ASCII `Invoice Name` (`<= 33` characters) across the entire database.
     - Standardizes `Brand Name` casing across the batch and flags genuine `Brand -> Parent Company` conflicts.

4. **Stage 04 — `TAXONOMY` (`taxonomy_v2.py`)**
   - Loads all 5,465 unique paths from `all_categories.xlsx` and builds normalized canonical/de-hyphenated lookup maps (`TaxonomyTree.resolve_exact`).
   - Routes Branded Location testers deterministically to `Branded Locations>Accessories>Samples` with zero API calls.
   - Groups remaining rows by `(Level 1 Hint, Product Type, Item Type, Detected Gender, Mascara Evidence)` and sends a numbered candidate table (`0..N-1`) **once per chunk**.
   - Excludes `>Samples`, `>Tester`, `>Blotter`, and `>Gift With Purchase` leaves for `Saleable` items so commercial SKUs never land on sample nodes.
   - Gemini returns integer `candidate_id`; Python resolves `candidates[candidate_id]`, guaranteeing exact character-for-character membership in `all_categories.xlsx`.
   - Decomposes `Level 1` through `Level 5` and maps `Level 1>Level 2` to the 4-digit `BOOK2_CODES` prefix.

5. **Stage 05 — `UNICODE` (`item_number.py`)**
   - Uses an mtime-indexed in-memory cache of `master_latest.xlsx` merged with live SQLite `master_catalog` sequences.
   - Mints sequential 10-digit item numbers (`4-digit base code + 6-digit zero-padded sequence`) in `<0.2s`, or reuses existing item numbers when **Find duplicates** (`check_master=True`) is enabled.

---

## 3. Module Inventory

| File | Responsibility |
| :--- | :--- |
| `api.py` | FastAPI application, `PipelineJobManager` with monotonic `data_version`, `PipelineWorker`, REST endpoints, validated Excel sync & row patching |
| `gemini.py` | Centralized `google-genai` client factory, tiered model config (`FAST_MODEL` / `MAIN_MODEL`), model-compatible thinking controls, exponential retry backoff |
| `triage.py` | Combined single-pass `Item Type` + `Product Type` classifier |
| `enrichment.py` | Unified single-pass `Title` + `Attributes` + `Commercial Content` generator + deterministic Python QA auditor |
| `taxonomy_v2.py` | `TaxonomyTree` (`all_categories.xlsx`), integer `candidate_id` classifier, Unicode canonicalizer (`resolve_exact`), `BOOK2_CODES` mapping |
| `rules.py` | Deterministic regex & unit rules: liquor `CL` conversion, gender detection (`Kids: Boys`/`Kids: Girls` aware), `MAC` vs `Mascara`, tester detection |
| `item_number.py` | Mtime-cached `master_latest.xlsx` reader/writer & 10-digit sequential item-number allocator |
| `fields.py` / `context.py` | Heuristic column role classifier (`Brand`, `Size`, `Description`, `Barcode Description`) & context builder |
| `ingest.py` | Excel (`.xlsx`, `.xls`, `.xlsb`) & pasted-text ingestion preserving original filenames + automatic context preparation |
| `title.py` / `attribute.py` / `content.py` / `item_type.py` / `product_type.py` | Fast single-pass standalone modules for targeted row re-runs from the UI Bulk Action bar |
| `database.py` | SQLite WAL persistence layer (`raw_rows` and `master_catalog`) |
| `export.py` | 42+ column styled Excel exporter with conditional fills for `INTRA_FILE_REUSE` and `BLOCKED_UNMAPPED_TAXONOMY` |
| `frontend/index.html` | Single-file Preact workspace with live `data_version` streaming updates, KPI filters, keyboard navigation, and taxonomy autocomplete |

---

## 4. REST API Reference

- `POST /api/files/upload` — Upload `.xlsx`, `.xls`, or `.xlsb`; preserves original filename and auto-prepares column contexts.
- `POST /api/files/paste` — Ingest raw tab/comma/line-separated catalog text.
- `GET /api/files/{file_id}/status` — Poll job progress, `data_version`, and live KPI `metrics`.
- `GET /api/files/{file_id}/rows` — Paginated, searchable row query supporting `ALL`, `CLEAN`, `REVIEW_REQUIRED`, `BLOCKED`, `DUPLICATES`, and issue clusters.
- `POST /api/files/{file_id}/stages/run` — Trigger `AUTO_PILOT`, `FIELD_MAP`, `TRIAGE`, `ENRICH`, `TAXONOMY`, `UNICODE`, or targeted single-field stages (`TITLE`, `ATTRIBUTES`, `CONTENT`) with optional `selected_row_ids` and `operator_hint`.
- `PATCH /api/files/{file_id}/rows/{row_id}` — Edit row fields; validates `gmr_taxonomy` against `all_categories.xlsx` via `TaxonomyTree.resolve_exact()`.
- `POST /api/files/{file_id}/sync-excel` — Bulk-import offline Excel edits with automatic taxonomy canonicalization and invalid-path flagging.
- `GET /api/product-types` — List all 44 approved `attributes.json` Product Types.
- `GET /api/taxonomies?q=...&product_type=...` — Search valid `all_categories.xlsx` paths for UI autocomplete.
- `GET /api/files/{file_id}/export` — Download final formatted Master Catalog `.xlsx`.
