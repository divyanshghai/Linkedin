"""Upload and image validation layer."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

from fastapi import HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from app.models.schemas import IngestResponse, UploadedImage
from app.services.config import get_settings

ALLOWED_FORMATS = {"PNG": ".png", "JPEG": ".jpg", "WEBP": ".webp"}
MAX_FILES = 20
MIN_FILES = 1
CANVAS_SIZE = (1080, 1350)


async def ingest_uploads(session_id: str, files: list[UploadFile]) -> IngestResponse:
    settings = get_settings()
    if len(files) < MIN_FILES or len(files) > MAX_FILES:
        raise HTTPException(status_code=400, detail=f"Upload between {MIN_FILES} and {MAX_FILES} images.")

    session_dir = settings.storage_path / session_id / "uploads"
    session_dir.mkdir(parents=True, exist_ok=True)

    seen_hashes: set[str] = set()
    saved: list[UploadedImage] = []
    skipped: list[str] = []

    for index, upload in enumerate(files, start=1):
        raw = await upload.read()
        filename = upload.filename or f"image-{index}"
        if len(raw) > settings.max_upload_mb * 1024 * 1024:
            raise HTTPException(status_code=413, detail=f"{filename} exceeds {settings.max_upload_mb}MB.")

        content_hash = hashlib.sha256(raw).hexdigest()
        if content_hash in seen_hashes:
            skipped.append(filename)
            continue
        seen_hashes.add(content_hash)

        try:
            with Image.open(io.BytesIO(raw)) as verifier:
                detected_format = verifier.format or ""
                verifier.verify()
            if detected_format not in ALLOWED_FORMATS:
                raise HTTPException(status_code=400, detail=f"{filename} must be PNG, JPG, or WEBP.")

            with Image.open(io.BytesIO(raw)) as image:
                image = image.convert("RGB")
                image.thumbnail(CANVAS_SIZE, Image.Resampling.LANCZOS)
                extension = ALLOWED_FORMATS[detected_format]
                output = session_dir / f"{index:02d}_{content_hash[:16]}{extension}"
                image.save(output, quality=94)
                saved.append(
                    UploadedImage(
                        image_id=content_hash[:16],
                        filename=filename,
                        content_hash=content_hash,
                        path=str(output),
                        width=image.width,
                        height=image.height,
                        format=detected_format,
                    )
                )
        except (UnidentifiedImageError, OSError) as exc:
            raise HTTPException(status_code=400, detail=f"{filename} is not a valid image.") from exc

    if not saved:
        raise HTTPException(status_code=400, detail="No unique valid images were uploaded.")

    manifest = session_dir.parent / "manifest.json"
    manifest.write_text(
        IngestResponse(
            session_id=session_id,
            saved_images=saved,
            saved_file_paths=[image.path for image in saved],
            duplicates_skipped=skipped,
        ).model_dump_json(indent=2),
        encoding="utf-8",
    )
    return IngestResponse(
        session_id=session_id,
        saved_images=saved,
        saved_file_paths=[image.path for image in saved],
        duplicates_skipped=skipped,
    )


def load_uploaded_images(session_id: str) -> list[UploadedImage]:
    manifest = get_settings().storage_path / session_id / "manifest.json"
    if not manifest.exists():
        return []
    return IngestResponse.model_validate_json(manifest.read_text(encoding="utf-8")).saved_images
