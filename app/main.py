import hashlib
from io import BytesIO
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from llama_index.core.schema import TextNode
from PIL import Image
from pydantic import BaseModel, Field

from app.layers.compose.generation_layer import GenerationLayer
from app.layers.compose.grounding_guard import GroundingGuard
from app.layers.compose.theme_analyzer import ThemeAnalyzer
from app.layers.publish.rendering_engine import RenderingEngine
from app.layers.transform.service import extract_infographic_data, semantic_chunker
from app.utils.settings import get_settings

settings = get_settings()
BASE_SESSION_DIR = Path("/tmp")
BASE_SESSION_DIR.mkdir(parents=True, exist_ok=True)


class StartSessionResponse(BaseModel):
    session_id: str


class IngestResponse(BaseModel):
    session_id: str = Field(..., description="Upload session identifier.")
    saved_file_paths: list[str] = Field(default_factory=list)


class AnalyzeResponse(BaseModel):
    session_id: str
    pointer_count: int
    pointers: list[dict[str, Any]]


class PointerResponse(BaseModel):
    session_id: str
    pointers: list[dict[str, Any]]
    approved: bool = False


class FeedbackRequest(BaseModel):
    approved: bool = False
    approved_topics: list[str] = Field(default_factory=list)


class FeedbackResponse(BaseModel):
    session_id: str
    approved: bool
    active_pointer_count: int


class GenerateResponse(BaseModel):
    session_id: str
    content: dict[str, Any]


class RenderResponse(BaseModel):
    session_id: str
    image_url: str


_SESSION_STATE: dict[str, dict[str, Any]] = {}

app = FastAPI(
    title=settings.app_name,
    debug=settings.app_debug,
)


@app.get("/health", tags=["system"])
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/session/start", response_model=StartSessionResponse, tags=["session"])
def start_session() -> StartSessionResponse:
    session_id = uuid4().hex
    session_dir = BASE_SESSION_DIR / session_id
    session_dir.mkdir(parents=True, exist_ok=True)
    _SESSION_STATE[session_id] = {
        "saved_file_paths": [],
        "corpus_nodes": [],
        "pointers": [],
        "approved": False,
        "generated_content": None,
        "rendered_image_path": None,
    }
    return StartSessionResponse(session_id=session_id)


@app.post("/ingest", response_model=IngestResponse, tags=["ingest"])
async def ingest_images(
    files: list[UploadFile] = File(...),
    session_id: str = Query(..., description="Session ID returned by /session/start"),
) -> IngestResponse:
    state = _SESSION_STATE.get(session_id)
    if state is None:
        raise HTTPException(status_code=404, detail="Unknown session_id. Start a session first.")

    allowed_mime_types = {"image/png", "image/jpeg", "image/webp"}
    mime_to_extension = {
        "image/png": ".png",
        "image/jpeg": ".jpg",
        "image/webp": ".webp",
    }
    min_file_count = 10
    max_file_count = 20
    max_file_size_bytes = 10 * 1024 * 1024

    file_count = len(files)
    if file_count < min_file_count or file_count > max_file_count:
        raise HTTPException(
            status_code=400,
            detail=f"File count must be between {min_file_count} and {max_file_count}.",
        )

    session_dir = BASE_SESSION_DIR / session_id
    session_dir.mkdir(parents=True, exist_ok=True)

    saved_file_paths: list[str] = []
    seen_hashes: set[str] = set()

    for index, upload in enumerate(files, start=1):
        if upload.content_type not in allowed_mime_types:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported MIME type for {upload.filename}: {upload.content_type}",
            )

        file_bytes = await upload.read()
        if len(file_bytes) > max_file_size_bytes:
            raise HTTPException(
                status_code=400,
                detail=f"File exceeds 10MB: {upload.filename}",
            )

        file_hash = hashlib.md5(file_bytes).hexdigest()
        if file_hash in seen_hashes:
            raise HTTPException(
                status_code=400,
                detail=f"Duplicate image detected: {upload.filename}",
            )
        seen_hashes.add(file_hash)

        try:
            image = Image.open(BytesIO(file_bytes))
            image.load()
        except Exception as exc:  # pragma: no cover - library-specific parsing failures
            raise HTTPException(
                status_code=400,
                detail=f"Invalid image file: {upload.filename}",
            ) from exc

        image.thumbnail((1080, 1350), Image.Resampling.LANCZOS)

        extension = mime_to_extension[upload.content_type]
        output_filename = f"{index:02d}_{file_hash}{extension}"
        output_path = session_dir / output_filename

        save_image = image
        if extension in {".jpg", ".webp"} and image.mode in {"RGBA", "LA", "P"}:
            save_image = image.convert("RGB")

        save_image.save(output_path)
        saved_file_paths.append(str(output_path))

    state["saved_file_paths"] = saved_file_paths
    state["corpus_nodes"] = []
    state["pointers"] = []
    state["approved"] = False
    state["generated_content"] = None
    state["rendered_image_path"] = None
    return IngestResponse(session_id=session_id, saved_file_paths=saved_file_paths)


@app.post("/analyze", response_model=AnalyzeResponse, tags=["compose"])
def analyze(session_id: str = Query(..., description="Session ID")) -> AnalyzeResponse:
    state = _SESSION_STATE.get(session_id)
    if state is None:
        raise HTTPException(status_code=404, detail="Unknown session_id.")

    saved_paths = state.get("saved_file_paths", [])
    if not saved_paths:
        raise HTTPException(status_code=400, detail="No ingested files found for this session.")

    corpus_nodes: list[TextNode] = []
    for image_path in saved_paths:
        extracted = extract_infographic_data(image_path=image_path)
        corpus_nodes.extend(semantic_chunker(extracted_data=extracted, source_image=image_path))

    analyzer = ThemeAnalyzer(session_id=session_id)
    analysis = analyzer.analyze_corpus(corpus_nodes)
    suggested_pointers = analyzer.suggest_topics(analysis)

    guard = GroundingGuard()
    grounded = guard.cleanse_pointers(suggested_pointers)
    cleaned_pointers = [item.pointer for item in grounded]

    state["corpus_nodes"] = corpus_nodes
    state["analysis"] = analysis.model_dump()
    state["pointers"] = cleaned_pointers
    state["approved"] = False
    state["generated_content"] = None
    state["rendered_image_path"] = None
    return AnalyzeResponse(
        session_id=session_id,
        pointer_count=len(cleaned_pointers),
        pointers=[pointer.model_dump() for pointer in cleaned_pointers],
    )


@app.get("/pointers/{session_id}", response_model=PointerResponse, tags=["compose"])
def get_pointers(session_id: str) -> PointerResponse:
    state = _SESSION_STATE.get(session_id)
    if state is None:
        raise HTTPException(status_code=404, detail="Unknown session_id.")
    pointers = state.get("pointers", [])
    return PointerResponse(
        session_id=session_id,
        pointers=[pointer.model_dump() for pointer in pointers],
        approved=bool(state.get("approved", False)),
    )


@app.post("/feedback/{session_id}", response_model=FeedbackResponse, tags=["compose"])
def submit_feedback(session_id: str, payload: FeedbackRequest) -> FeedbackResponse:
    state = _SESSION_STATE.get(session_id)
    if state is None:
        raise HTTPException(status_code=404, detail="Unknown session_id.")

    pointers = state.get("pointers", [])
    if payload.approved_topics:
        selected = set(payload.approved_topics)
        pointers = [pointer for pointer in pointers if pointer.topic in selected]
        state["pointers"] = pointers

    state["approved"] = payload.approved
    if not payload.approved:
        state["generated_content"] = None
        state["rendered_image_path"] = None

    return FeedbackResponse(
        session_id=session_id,
        approved=payload.approved,
        active_pointer_count=len(state.get("pointers", [])),
    )


@app.post("/generate/{session_id}", response_model=GenerateResponse, tags=["compose"])
def generate_content(session_id: str) -> GenerateResponse:
    state = _SESSION_STATE.get(session_id)
    if state is None:
        raise HTTPException(status_code=404, detail="Unknown session_id.")
    if not state.get("approved", False):
        raise HTTPException(
            status_code=400,
            detail="Pointers are not approved. Submit feedback with approved=true first.",
        )

    pointers = state.get("pointers", [])
    if not pointers:
        raise HTTPException(status_code=400, detail="No pointers available to generate content.")

    style_fingerprint = {
        "font_style": "modern",
        "color_palette_feel": "professional",
        "spacing_density": "comfortable",
    }
    generation_layer = GenerationLayer()
    content = generation_layer.generate_infographic_content(
        session_id=session_id,
        pointers=pointers,
        style_fingerprint=style_fingerprint,
    )

    state["generated_content"] = content
    state["style_fingerprint"] = {
        **style_fingerprint,
        "layout_type": content.get("layout_type", "single-column"),
    }
    state["rendered_image_path"] = None
    return GenerateResponse(session_id=session_id, content=content)


@app.get("/render/{session_id}", response_model=RenderResponse, tags=["publish"])
def render_infographic(session_id: str) -> RenderResponse:
    state = _SESSION_STATE.get(session_id)
    if state is None:
        raise HTTPException(status_code=404, detail="Unknown session_id.")

    generated_content = state.get("generated_content")
    if not generated_content:
        raise HTTPException(
            status_code=400,
            detail="No generated content for this session. Run /generate/{session_id} first.",
        )

    renderer = RenderingEngine(output_dir=BASE_SESSION_DIR / session_id)
    image_path = renderer.render_infographic(
        session_id=session_id,
        infographic_content=generated_content,
        style_fingerprint=state.get("style_fingerprint", {}),
    )
    state["rendered_image_path"] = image_path
    return RenderResponse(session_id=session_id, image_url=f"/render/{session_id}/image")


@app.get("/render/{session_id}/image", tags=["publish"])
def get_rendered_image(session_id: str) -> FileResponse:
    state = _SESSION_STATE.get(session_id)
    if state is None:
        raise HTTPException(status_code=404, detail="Unknown session_id.")

    image_path = state.get("rendered_image_path")
    if not image_path or not Path(image_path).exists():
        raise HTTPException(status_code=404, detail="Rendered image not found for session.")

    return FileResponse(path=image_path, media_type="image/png", filename=f"{session_id}.png")
