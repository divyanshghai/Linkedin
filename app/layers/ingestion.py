"""Layer 3: Ingestion."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from PIL import Image, UnidentifiedImageError

from app.models.schemas import IngestResponse

router = APIRouter(prefix="/ingest", tags=["ingestion"])

MAX_FILES = 20
MIN_FILES = 2
MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024
MAX_WIDTH = 1080
MAX_HEIGHT = 1350
ALLOWED_FORMATS = {"PNG": ".png", "JPEG": ".jpg", "WEBP": ".webp"}


@router.post("", response_model=IngestResponse)
async def ingest_files(
    session_id: str = Query(..., min_length=1),
    files: list[UploadFile] = File(...),
) -> IngestResponse:
    """Ingest and preprocess uploaded image files."""
    file_count = len(files)
    if file_count < MIN_FILES:
        raise HTTPException(
            status_code=400,
            detail=f"At least {MIN_FILES} files are required for ingestion.",
        )
    if file_count > MAX_FILES:
        raise HTTPException(
            status_code=400,
            detail=f"No more than {MAX_FILES} files are allowed per request.",
        )

    session_dir = Path("/tmp") / session_id
    session_dir.mkdir(parents=True, exist_ok=True)

    seen_hashes: set[str] = set()
    saved_file_paths: list[str] = []
    duplicates_skipped: list[str] = []

    for file in files:
        raw_bytes = await file.read()

        if len(raw_bytes) > MAX_FILE_SIZE_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"File '{file.filename or 'unknown'}' exceeds 10MB size limit.",
            )

        md5_hash = hashlib.md5(raw_bytes).hexdigest()
        if md5_hash in seen_hashes:
            duplicates_skipped.append(file.filename or "unknown")
            continue

        seen_hashes.add(md5_hash)

        try:
            with Image.open(io.BytesIO(raw_bytes)) as verifier:
                detected_format = verifier.format
                verifier.verify()
        except (UnidentifiedImageError, OSError):
            raise HTTPException(
                status_code=400,
                detail=f"File '{file.filename or 'unknown'}' is not a valid image.",
            ) from None

        if detected_format not in ALLOWED_FORMATS:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"File '{file.filename or 'unknown'}' must be PNG, JPG/JPEG, or WEBP."
                ),
            )

        with Image.open(io.BytesIO(raw_bytes)) as image:
            processed_image = image.convert("RGB") if image.mode in ("RGBA", "P") else image
            processed_image.thumbnail((MAX_WIDTH, MAX_HEIGHT), Image.Resampling.LANCZOS)

            output_path = session_dir / f"{md5_hash}{ALLOWED_FORMATS[detected_format]}"
            processed_image.save(output_path)
            saved_file_paths.append(str(output_path))

    return IngestResponse(
        session_id=session_id,
        saved_file_paths=saved_file_paths,
        duplicates_skipped=duplicates_skipped,
    )
