"""Layer 4: Vision Extraction."""

from __future__ import annotations

import base64
import hashlib
import json
import mimetypes
from pathlib import Path

from anthropic import Anthropic
from llama_index.core.schema import TextNode
from PIL import Image
from pydantic import ValidationError

from app.models.infographic import InfographicData
from app.utils.settings import get_settings

ANTHROPIC_MODEL = "claude-3-5-sonnet-20241022"
MAX_RETRIES = 3
CACHE_DIR = Path("/tmp/cache")
SYSTEM_PROMPT = (
    "You are an infographic analyst. Examine this LinkedIn infographic image carefully. "
    "Return ONLY valid JSON with no markdown, no explanation, matching exactly this "
    "structure: {title: str, sections: [{heading: str, bullets: [str]}], layout_type: "
    "one of single/multi/grid/timeline, tone: one of professional/casual/inspirational, "
    "visual_hierarchy: [str], style_fingerprint: {font_style: str, color_palette_feel: str, "
    "spacing_density: one of compact/balanced/airy}}"
)


def _infer_media_type(path: Path) -> str:
    media_type, _ = mimetypes.guess_type(str(path))
    if media_type in {"image/png", "image/jpeg", "image/webp"}:
        return media_type

    suffix_map = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
    }
    return suffix_map.get(path.suffix.lower(), "image/jpeg")


def _normalize_layout_type(payload: dict) -> dict:
    normalized = dict(payload)
    layout_value = normalized.get("layout_type")
    layout_map = {
        "single": "single-column",
        "multi": "multi-column",
        "single-column": "single-column",
        "multi-column": "multi-column",
        "grid": "grid",
        "timeline": "timeline",
    }
    if isinstance(layout_value, str):
        normalized["layout_type"] = layout_map.get(layout_value.strip().lower(), layout_value)
    return normalized


def _extract_json_text(raw_text: str) -> str:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.removeprefix("```json").removeprefix("```").strip()
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3].strip()
    return cleaned


def extract_infographic_data(image_path: str) -> InfographicData:
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image does not exist: {image_path}")

    with Image.open(path):
        image_bytes = path.read_bytes()

    md5_hash = hashlib.md5(image_bytes).hexdigest()
    cache_path = CACHE_DIR / f"{md5_hash}.json"

    if cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            cached = _normalize_layout_type(cached)
            return InfographicData(**cached)
        except (json.JSONDecodeError, ValidationError):
            # Ignore corrupted/invalid cache entries and re-extract.
            pass

    settings = get_settings()
    if not settings.anthropic_api_key:
        raise ValueError("Missing Anthropic API key. Set `ANTHROPIC_API_KEY` in environment.")

    client = Anthropic(api_key=settings.anthropic_api_key)
    image_b64 = base64.b64encode(image_bytes).decode("utf-8")
    media_type = _infer_media_type(path)

    last_error: Exception | None = None
    for _ in range(MAX_RETRIES):
        try:
            response = client.messages.create(
                model=ANTHROPIC_MODEL,
                max_tokens=1200,
                system=SYSTEM_PROMPT,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": media_type,
                                    "data": image_b64,
                                },
                            }
                        ],
                    }
                ],
            )
            raw_text = "".join(
                block.text for block in response.content if getattr(block, "type", None) == "text"
            ).strip()
            parsed = json.loads(_extract_json_text(raw_text))
            normalized = _normalize_layout_type(parsed)
            validated = InfographicData(**normalized)

            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(
                json.dumps(validated.model_dump(), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            return validated
        except Exception as exc:  # Retry on any failure per requirement.
            last_error = exc

    raise RuntimeError(
        f"Failed to extract infographic data after {MAX_RETRIES} attempts."
    ) from last_error


def make_text_nodes(data: InfographicData, source_image: str) -> list[TextNode]:
    nodes: list[TextNode] = []
    for index, section in enumerate(data.sections):
        text = f"{section.heading} {' '.join(section.bullets)}"
        nodes.append(
            TextNode(
                text=text,
                metadata={
                    "source_image": source_image,
                    "section_index": index,
                    "layout_type": data.layout_type,
                    "tone": data.tone,
                },
            )
        )
    return nodes
