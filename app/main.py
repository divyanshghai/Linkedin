import hashlib
from io import BytesIO
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image

from app.models.ingest import IngestResponse
from app.utils.settings import get_settings

settings = get_settings()

app = FastAPI(
    title=settings.app_name,
    debug=settings.app_debug,
)


@app.get("/health", tags=["system"])
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/ingest", response_model=IngestResponse, tags=["ingest"])
async def ingest_images(files: list[UploadFile] = File(...)) -> IngestResponse:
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

    session_id = uuid4().hex
    session_dir = Path("/tmp") / session_id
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

    return IngestResponse(session_id=session_id, saved_file_paths=saved_file_paths)
