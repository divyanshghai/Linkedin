from __future__ import annotations

import json
import os
from base64 import b64encode
from pathlib import Path
from typing import Any

from anthropic import Anthropic


SYSTEM_PROMPT = (
    "Extract the writing style from this LinkedIn post screenshot. "
    "Return JSON: {tone, hook_pattern, emoji_density, hashtag_count, avg_sentence_length, format_style}"
)


class StyleExtractor:
    def __init__(self, cache_path: str | Path = "backend/style_profile.json") -> None:
        self.cache_path = Path(cache_path)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        api_key = os.getenv("ANTHROPIC_API_KEY", "")
        self.client = Anthropic(api_key=api_key) if api_key else None

    def extract(self, image_paths: list[Path]) -> dict[str, Any]:
        if not image_paths:
            return {"profiles": [], "aggregate": {}}

        profiles: list[dict[str, Any]] = []
        for image_path in image_paths:
            profiles.append(self._extract_single(image_path))

        aggregate = self._aggregate(profiles)
        payload = {"profiles": profiles, "aggregate": aggregate}
        self.cache_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload

    def load_cached(self) -> dict[str, Any]:
        if not self.cache_path.exists():
            return {"profiles": [], "aggregate": {}}
        try:
            return json.loads(self.cache_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {"profiles": [], "aggregate": {}}

    def _extract_single(self, image_path: Path) -> dict[str, Any]:
        if not self.client:
            return {
                "image": image_path.name,
                "tone": "professional",
                "hook_pattern": "question + insight",
                "emoji_density": "low",
                "hashtag_count": 3,
                "avg_sentence_length": 15,
                "format_style": "short_paragraphs",
                "source": "fallback",
            }

        media_type = "image/jpeg"
        suffix = image_path.suffix.lower()
        if suffix == ".png":
            media_type = "image/png"
        elif suffix == ".webp":
            media_type = "image/webp"

        encoded_image = b64encode(image_path.read_bytes()).decode("utf-8")
        response = self.client.messages.create(
            model="claude-sonnet-4-0",
            max_tokens=512,
            system=SYSTEM_PROMPT,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Return only the requested JSON object."},
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": media_type,
                                "data": encoded_image,
                            },
                        },
                    ],
                }
            ],
        )
        text_output = "".join(
            block.text for block in response.content if getattr(block, "type", "") == "text"
        ).strip()
        data = self._safe_json(text_output)
        data["image"] = image_path.name
        data["source"] = "claude-sonnet-4-0"
        return data

    @staticmethod
    def _safe_json(raw_text: str) -> dict[str, Any]:
        raw_text = raw_text.strip()
        if raw_text.startswith("```"):
            raw_text = raw_text.strip("`")
            if raw_text.startswith("json"):
                raw_text = raw_text[4:].strip()
        try:
            parsed = json.loads(raw_text)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
        return {
            "tone": "professional",
            "hook_pattern": "insight-first",
            "emoji_density": "low",
            "hashtag_count": 3,
            "avg_sentence_length": 15,
            "format_style": "short_paragraphs",
        }

    @staticmethod
    def _aggregate(profiles: list[dict[str, Any]]) -> dict[str, Any]:
        if not profiles:
            return {}

        def mode(key: str, fallback: str) -> str:
            counts: dict[str, int] = {}
            for item in profiles:
                value = str(item.get(key, fallback))
                counts[value] = counts.get(value, 0) + 1
            return sorted(counts.items(), key=lambda x: (-x[1], x[0]))[0][0]

        hashtag_avg = round(
            sum(int(item.get("hashtag_count", 0)) for item in profiles) / len(profiles), 2
        )
        sentence_avg = round(
            sum(float(item.get("avg_sentence_length", 0)) for item in profiles) / len(profiles), 2
        )

        return {
            "tone": mode("tone", "professional"),
            "hook_pattern": mode("hook_pattern", "insight-first"),
            "emoji_density": mode("emoji_density", "low"),
            "hashtag_count": hashtag_avg,
            "avg_sentence_length": sentence_avg,
            "format_style": mode("format_style", "short_paragraphs"),
        }
