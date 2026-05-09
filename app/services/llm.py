"""Optional LLM provider helpers with schema validation and retries."""

from __future__ import annotations

import base64
import json
import mimetypes
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from app.services.config import get_settings

T = TypeVar("T", bound=BaseModel)
MAX_RETRIES = 3


def _strip_json(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.removeprefix("```json").removeprefix("```").strip()
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3].strip()
    return cleaned


def refine_image_schema_with_llm(
    image_path: str,
    draft: T,
    schema_type: type[T],
    prompt: str,
) -> T:
    """Use Claude 3.5 Sonnet first, GPT-4o second, and return the validated schema."""
    settings = get_settings()
    media_type = mimetypes.guess_type(image_path)[0] or "image/png"
    image_b64 = base64.b64encode(Path(image_path).read_bytes()).decode("utf-8")
    last_error: Exception | None = None

    for _ in range(MAX_RETRIES):
        try:
            if settings.anthropic_api_key:
                from anthropic import Anthropic

                client = Anthropic(api_key=settings.anthropic_api_key)
                response = client.messages.create(
                    model="claude-3-5-sonnet-20241022",
                    max_tokens=1800,
                    system=prompt,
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
                                },
                                {
                                    "type": "text",
                                    "text": "Refine this draft and return only valid JSON:\n"
                                    + draft.model_dump_json(),
                                },
                            ],
                        }
                    ],
                )
                raw = "".join(block.text for block in response.content if getattr(block, "type", "") == "text")
                return schema_type.model_validate(json.loads(_strip_json(raw)))

            if settings.openai_api_key:
                from openai import OpenAI

                client = OpenAI(api_key=settings.openai_api_key)
                response = client.chat.completions.create(
                    model="gpt-4o",
                    response_format={"type": "json_object"},
                    messages=[
                        {"role": "system", "content": prompt},
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "text",
                                    "text": "Refine this draft and return only valid JSON:\n"
                                    + draft.model_dump_json(),
                                },
                                {
                                    "type": "image_url",
                                    "image_url": {"url": f"data:{media_type};base64,{image_b64}"},
                                },
                            ],
                        },
                    ],
                )
                raw = response.choices[0].message.content or "{}"
                return schema_type.model_validate(json.loads(_strip_json(raw)))
            return draft
        except (json.JSONDecodeError, ValidationError, RuntimeError, ValueError) as exc:
            last_error = exc

    refined = draft.model_copy(deep=True)
    if hasattr(refined, "warnings"):
        refined.warnings.append(f"LLM schema refinement failed after retries: {last_error}")
    return refined
