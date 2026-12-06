# GMR Master Catalog Engine v3.0

Fast, cost-optimized local catalog enrichment, schema-attribute generation, authoritative `all_categories.xlsx` taxonomy classification, and sequential 10-digit item-number engine for GMR Duty-Free & Travel Retail.

## Quick Start

1. **Create `.env` from `.env.example`** (rotate any previously exposed key first):
   ```bash
   cp .env.example .env
   # Edit .env and set GEMINI_API_KEY=<your_api_key>
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Start the server:**
   ```bash
   uvicorn api:app --host 0.0.0.0 --port 8000
   ```

4. **Open Workspace:** Navigate to `http://localhost:8000` in your browser.

See **`DOCUMENTATION.md`** and **`GMR_Product_Data_Handover_v3.docx`** for the complete root-cause audit, stage consolidation architecture, taxonomy validation rules, and API reference.
