import base64
import json
import mimetypes
from pathlib import Path
from urllib import error, request

from llama_index.core.schema import TextNode
from pydantic import ValidationError

from app.models.infographic import InfographicData
from app.utils.settings import get_settings

ANTHROPIC_API_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_MODEL = "claude-3-5-sonnet-20241022"
MAX_PARSE_RETRIES = 3

SYSTEM_PROMPT = """
You are extracting structured infographic data from an image.
Return ONLY valid JSON and no extra commentary, markdown, or code fences.
The JSON must exactly contain these fields:
- title: string
- sections: list of objects { heading: string, bullets: list[string] }
- layout_type: one of ["single-column", "multi-column", "grid", "timeline"]
- tone: one of ["professional", "casual", "inspirational"]
- visual_hierarchy: list of element types in order of prominence
- style_fingerprint: object {
    font_style: string,
    color_palette_feel: string,
    spacing_density: string
  }
""".strip()


def _get_media_type(image_path: Path) -> str:
    media_type, _ = mimetypes.guess_type(str(image_path))
    if media_type in {"image/png", "image/jpeg", "image/webp"}:
        return media_type
    extension_map = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
    }
    return extension_map.get(image_path.suffix.lower(), "image/jpeg")


def _extract_json_text(raw_text: str) -> str:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.removeprefix("```json").removeprefix("```").strip()
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3].strip()
    return cleaned


def _call_anthropic(image_b64: str, media_type: str) -> str:
    settings = get_settings()
    if not settings.anthropic_api_key:
        raise ValueError(
            "Missing Anthropic API key. Set `ANTHROPIC_API_KEY` in the environment."
        )

    payload = {
        "model": ANTHROPIC_MODEL,
        "max_tokens": 1200,
        "system": SYSTEM_PROMPT,
        "messages": [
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
                    },
                    {
                        "type": "text",
                        "text": "Extract the infographic metadata and structure as requested.",
                    },
                ],
            }
        ],
    }

    data = json.dumps(payload).encode("utf-8")
    req = request.Request(
        ANTHROPIC_API_URL,
        data=data,
        headers={
            "content-type": "application/json",
            "x-api-key": settings.anthropic_api_key,
            "anthropic-version": "2023-06-01",
        },
        method="POST",
    )

    try:
        with request.urlopen(req, timeout=60) as resp:
            body = resp.read().decode("utf-8")
    except error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"Anthropic API error {exc.code}: {err_body}") from exc
    except error.URLError as exc:
        raise RuntimeError(f"Anthropic API connection failed: {exc}") from exc

    decoded = json.loads(body)
    text_blocks = [
        block.get("text", "")
        for block in decoded.get("content", [])
        if block.get("type") == "text"
    ]
    if not text_blocks:
        raise RuntimeError("Anthropic API returned no text content.")
    return "\n".join(text_blocks).strip()


def extract_infographic_data(image_path: str) -> dict:
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image does not exist: {image_path}")

    image_bytes = path.read_bytes()
    image_b64 = base64.b64encode(image_bytes).decode("utf-8")
    media_type = _get_media_type(path)

    parse_error: Exception | None = None
    for _ in range(MAX_PARSE_RETRIES):
        raw_text = _call_anthropic(image_b64=image_b64, media_type=media_type)
        json_text = _extract_json_text(raw_text)
        try:
            parsed = json.loads(json_text)
            validated = InfographicData.model_validate(parsed)
            return validated.model_dump()
        except (json.JSONDecodeError, ValidationError) as exc:
            parse_error = exc

    raise ValueError(
        f"Failed to parse valid infographic JSON after {MAX_PARSE_RETRIES} attempts: "
        f"{parse_error}"
    )


def semantic_chunker(extracted_data: dict, source_image: str) -> list[TextNode]:
    validated = InfographicData.model_validate(extracted_data)
    nodes: list[TextNode] = []

    for section_index, section in enumerate(validated.sections):
        bullet_lines = "\n".join(f"- {bullet}" for bullet in section.bullets)
        node_text = f"{section.heading}\n{bullet_lines}"
        nodes.append(
            TextNode(
                text=node_text,
                metadata={
                    "source_image": source_image,
                    "section_index": section_index,
                    "layout_type": validated.layout_type,
                    "tone": validated.tone,
                },
            )
        )

    return nodes


def run_transform() -> None:
    """Placeholder for broader transform orchestration logic."""
    return None
