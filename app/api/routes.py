"""FastAPI routes for the complete infographic workflow."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse

from app.models.schemas import (
    AnalyzeResponse,
    FeedbackRequest,
    GenerateRequest,
    GeneratedInfographic,
    IngestResponse,
    SessionSnapshot,
)
from app.retrieval.store import EmbeddingIndex
from app.services.config import get_settings
from app.services.extraction import analyze_images, cached_analysis_path
from app.services.generation import apply_feedback, generate_infographic
from app.services.rendering import RenderingService
from app.services.session_store import SessionStore
from app.services.topics import suggest_opportunities
from app.services.upload import ingest_uploads, load_uploaded_images

router = APIRouter()
store = SessionStore()


def _require_session(session_id: str) -> SessionSnapshot:
    snapshot = store.load(session_id)
    if snapshot is None:
        raise HTTPException(status_code=404, detail="Unknown session. Start a session first.")
    return snapshot


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "storage": str(get_settings().storage_path), "state": store.backend_name}


@router.post("/session/start")
def start_session() -> dict[str, str]:
    session_id = uuid4().hex
    store.create(session_id)
    (get_settings().storage_path / session_id).mkdir(parents=True, exist_ok=True)
    return {"session_id": session_id}


@router.get("/session/{session_id}", response_model=SessionSnapshot)
def get_session(session_id: str) -> SessionSnapshot:
    return _require_session(session_id)


@router.post("/ingest", response_model=IngestResponse)
async def ingest(session_id: str = Query(...), files: list[UploadFile] = File(...)) -> IngestResponse:
    snapshot = _require_session(session_id)
    response = await ingest_uploads(session_id=session_id, files=files)
    snapshot.analysis = None
    snapshot.opportunities = []
    snapshot.generated = None
    snapshot.rendered_png = None
    snapshot.rendered_gif = None
    store.save(snapshot)
    return response


@router.post("/analyze", response_model=AnalyzeResponse)
def analyze(session_id: str = Query(...)) -> AnalyzeResponse:
    snapshot = _require_session(session_id)
    uploads = load_uploaded_images(session_id)
    if not uploads:
        raise HTTPException(status_code=400, detail="Upload images before analysis.")

    analysis = analyze_images(session_id=session_id, uploads=uploads)
    index = EmbeddingIndex(session_id=session_id)
    index.build_from_analysis(analysis)
    opportunities = suggest_opportunities(analysis, index)

    snapshot.analysis = analysis
    snapshot.opportunities = opportunities
    snapshot.generated = None
    snapshot.rendered_png = None
    snapshot.rendered_gif = None
    store.save(snapshot)

    analysis_path = cached_analysis_path(session_id, get_settings().storage_path)
    analysis_path.parent.mkdir(parents=True, exist_ok=True)
    analysis_path.write_text(analysis.model_dump_json(indent=2), encoding="utf-8")
    return AnalyzeResponse(session_id=session_id, analysis=analysis, opportunities=opportunities)


@router.post("/generate/{session_id}", response_model=GeneratedInfographic)
def generate(session_id: str, request: GenerateRequest | None = None) -> GeneratedInfographic:
    snapshot = _require_session(session_id)
    if snapshot.analysis is None:
        raise HTTPException(status_code=400, detail="Run analysis before generation.")
    request = request or GenerateRequest()
    selected_ids = set(request.opportunity_ids)
    opportunities = [
        item.model_copy(update={"approved": (not selected_ids or item.id in selected_ids)})
        for item in snapshot.opportunities
    ]
    generated = generate_infographic(
        session_id=session_id,
        analysis=snapshot.analysis,
        opportunities=opportunities,
        user_direction=request.user_direction,
    )
    snapshot.generated = generated
    snapshot.round_number = 0
    snapshot.rendered_png = None
    snapshot.rendered_gif = None
    store.save(snapshot)
    return generated


@router.post("/feedback/{session_id}", response_model=GeneratedInfographic)
def feedback(session_id: str, request: FeedbackRequest) -> GeneratedInfographic:
    snapshot = _require_session(session_id)
    if snapshot.generated is None:
        raise HTTPException(status_code=400, detail="Generate content before editing.")
    if snapshot.round_number >= snapshot.max_rounds:
        raise HTTPException(status_code=400, detail="Maximum 10 feedback rounds reached.")
    snapshot.generated = apply_feedback(snapshot.generated, request)
    snapshot.round_number += 1
    snapshot.rendered_png = None
    snapshot.rendered_gif = None
    store.save(snapshot)
    return snapshot.generated


@router.post("/render/{session_id}")
def render(session_id: str) -> dict[str, str]:
    snapshot = _require_session(session_id)
    if snapshot.generated is None:
        raise HTTPException(status_code=400, detail="Generate content before rendering.")
    png_path = RenderingService().render_png(snapshot.generated)
    snapshot.rendered_png = png_path
    store.save(snapshot)
    return {"png_url": f"/export/{session_id}/png", "png_path": png_path}


@router.post("/render/{session_id}/gif")
def render_gif(session_id: str) -> dict[str, str]:
    snapshot = _require_session(session_id)
    if snapshot.generated is None:
        raise HTTPException(status_code=400, detail="Generate content before rendering.")
    gif_path = RenderingService().render_gif(snapshot.generated)
    snapshot.rendered_gif = gif_path
    store.save(snapshot)
    return {"gif_url": f"/export/{session_id}/gif", "gif_path": gif_path}


@router.get("/export/{session_id}/png")
def export_png(session_id: str) -> FileResponse:
    snapshot = _require_session(session_id)
    path = Path(snapshot.rendered_png or "")
    if not path.exists():
        raise HTTPException(status_code=404, detail="PNG has not been rendered yet.")
    return FileResponse(path=path, filename="infographic.png", media_type="image/png")


@router.get("/export/{session_id}/gif")
def export_gif(session_id: str) -> FileResponse:
    snapshot = _require_session(session_id)
    path = Path(snapshot.rendered_gif or "")
    if not path.exists():
        raise HTTPException(status_code=404, detail="GIF has not been rendered yet.")
    return FileResponse(path=path, filename="carousel.gif", media_type="image/gif")
