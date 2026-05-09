# AI Infographic Intelligence Platform

A complete local prototype for understanding uploaded infographic images, finding missing content opportunities, generating improved LinkedIn-style infographic copy, and exporting polished PNG/GIF deliverables.

## What It Does

1. Upload 1-20 PNG/JPG/WEBP infographic images, with 10MB validation and duplicate filtering.
2. Extract OCR text, titles, sections, bullets, layout signals, visual hierarchy, and style fingerprints.
3. Build embeddings with Cohere `embed-v3` when configured, or deterministic local hash embeddings for demos without keys.
4. Store/search vectors in memory by default, with ChromaDB integration enabled by `ENABLE_CHROMA=true`.
5. Detect 5-8 non-duplicate topic opportunities using cosine similarity and style compatibility.
6. Generate structured infographic content with editable sections.
7. Maintain human feedback state with Redis, falling back to fakeredis if Redis is not running.
8. Render a 1080x1350 infographic using Jinja2 + Tailwind + Puppeteer, with a Pillow fallback.
9. Export PNG and optional GIF deliverables from the Streamlit UI.

## Architecture

```text
app/
  api/                 FastAPI routes
  models/              Pydantic v2 schemas
  prompts/             Extraction and generation prompt contracts
  rendering/           Tailwind/Jinja template and Puppeteer renderer
  retrieval/           Embedding + Chroma retrieval
  services/            Upload, extraction, topic, generation, rendering, session state
frontend/
  streamlit_app.py     Demo UI
data/
  sessions/            Local uploads and rendered outputs
  chroma/              ChromaDB persistence
```

The prototype is intentionally modular but not overbuilt. Each workflow layer has a small service with typed inputs/outputs, predictable fallbacks, and structured errors.

## Setup

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Optional Puppeteer setup for the highest fidelity renderer:

```bash
npm install
```

Optional OCR setup:

- Install Tesseract locally and make sure the `tesseract` binary is on your PATH.
- If Tesseract is missing, the pipeline still runs using visual/layout heuristics.

## Run

Start the API:

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

Start the UI in another terminal:

```bash
streamlit run frontend/streamlit_app.py
```

Open the Streamlit URL, upload reference images, then follow the numbered workflow.

## API Flow

```text
POST /session/start
POST /ingest?session_id=...
POST /analyze?session_id=...
POST /generate/{session_id}
POST /feedback/{session_id}
POST /render/{session_id}
GET  /export/{session_id}/png
POST /render/{session_id}/gif
GET  /export/{session_id}/gif
```

## Design Decisions

- Robust demo behavior comes first: missing Redis, Cohere, Puppeteer, or Tesseract does not hard-crash the workflow.
- API keys are optional. Add `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, and `COHERE_API_KEY` in `.env` to extend the prototype with live providers.
- All key objects validate through Pydantic v2 schemas.
- Rendering targets LinkedIn carousel dimensions: `1080x1350`.
- Feedback is capped at 10 rounds per session to keep iteration controlled.

## Notes

The deterministic fallback generator is designed for stable prototype demos. It produces grounded, editable infographic drafts from extracted source themes and topic opportunities without pretending to be a full production LLM pipeline.
