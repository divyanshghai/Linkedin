"""Layer 8: Generation."""

from __future__ import annotations

import json
import math
import os
from typing import Any

import redis
from anthropic import Anthropic
from pydantic import BaseModel, Field, ValidationError

from app.layers.embeddings import EmbeddingStore
from app.models.infographic import StyleFingerprint
from app.models.theme import TopicPointer

ANTHROPIC_MODEL = "claude-sonnet-4-20250514"
MAX_RETRIES = 3
REDIS_TTL_SECONDS = 60 * 60


class InfographicSectionContent(BaseModel):
    heading: str = Field(..., min_length=1)
    body: str = Field(..., min_length=1)
    visual_cue: str = Field(..., min_length=1)


class InfographicContent(BaseModel):
    title: str = Field(..., min_length=1)
    subtitle: str = Field(..., min_length=1)
    sections: list[InfographicSectionContent] = Field(..., min_length=1)
    cta: str = Field(..., min_length=1)
    color_theme: str = Field(..., min_length=1)
    layout_type: str = Field(..., min_length=1)


class OutputValidator:
    @staticmethod
    def _cosine_similarity(a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(y * y for y in b))
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return dot / (norm_a * norm_b)

    @staticmethod
    def _to_float_vectors(embeddings: Any) -> list[list[float]]:
        if hasattr(embeddings, "float") and embeddings.float is not None:
            return embeddings.float
        if isinstance(embeddings, list):
            return embeddings
        raise RuntimeError("Unexpected embedding format from Cohere.")

    def validate(self, content: InfographicContent, nodes: list, store: EmbeddingStore) -> dict:
        section_bodies = [section.body for section in content.sections if section.body.strip()]
        corpus_texts = [getattr(node, "text", "").strip() for node in nodes if getattr(node, "text", "").strip()]

        warnings: list[str] = []
        if not section_bodies or not corpus_texts:
            return {"passed": True, "warnings": warnings}

        section_resp = store._cohere.embed(
            texts=section_bodies,
            model="embed-english-v3.0",
            input_type="search_query",
        )
        corpus_resp = store._cohere.embed(
            texts=corpus_texts,
            model="embed-english-v3.0",
            input_type="search_document",
        )
        section_vectors = self._to_float_vectors(getattr(section_resp, "embeddings", None))
        corpus_vectors = self._to_float_vectors(getattr(corpus_resp, "embeddings", None))

        for index, section_vector in enumerate(section_vectors):
            best_similarity = max(
                (self._cosine_similarity(section_vector, corpus_vector) for corpus_vector in corpus_vectors),
                default=0.0,
            )
            if best_similarity < 0.6:
                warnings.append(
                    f"Section {index + 1} may be ungrounded (max similarity={best_similarity:.3f})."
                )

        return {"passed": len(warnings) == 0, "warnings": warnings}


class GenerationLayer:
    def __init__(self):
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError("Missing Anthropic API key. Set `ANTHROPIC_API_KEY` in environment.")
        self._anthropic = Anthropic(api_key=api_key)
        self._validator = OutputValidator()
        self._redis = redis.from_url(os.getenv("REDIS_URL", "redis://localhost:6379"))

    @staticmethod
    def _strip_code_fences(text: str) -> str:
        cleaned = text.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.removeprefix("```json").removeprefix("```").strip()
            if cleaned.endswith("```"):
                cleaned = cleaned[:-3].strip()
        return cleaned

    @staticmethod
    def _pointer_to_bullet(pointer: TopicPointer) -> str:
        return f"- {pointer.topic}: {pointer.rationale}"

    def _call_claude(self, system_prompt: str, user_prompt: str) -> str:
        response = self._anthropic.messages.create(
            model=ANTHROPIC_MODEL,
            max_tokens=1400,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        )
        text = "".join(
            block.text for block in response.content if getattr(block, "type", None) == "text"
        ).strip()
        if not text:
            raise RuntimeError("Claude returned empty response.")
        return self._strip_code_fences(text)

    def generate(
        self,
        session_id: str,
        pointers: list[TopicPointer],
        style_fp: StyleFingerprint,
        corpus_nodes: list,
    ) -> InfographicContent:
        corpus_text = "\n\n".join(getattr(node, "text", "") for node in corpus_nodes).strip()
        corpus_text = corpus_text[:3000]
        pointer_list = "\n".join(self._pointer_to_bullet(pointer) for pointer in pointers)

        system_prompt = (
            "You generate structured LinkedIn infographic content. Every factual claim must be "
            "grounded in the provided corpus text. Return ONLY valid JSON matching: "
            "{title, subtitle, sections: [{heading, body, visual_cue}], cta, color_theme, layout_type}"
        )
        user_prompt = (
            "Corpus text:\n"
            f"{corpus_text}\n\n"
            "Topic pointers:\n"
            f"{pointer_list}\n\n"
            "Style fingerprint JSON:\n"
            f"{json.dumps(style_fp.model_dump(), ensure_ascii=False)}\n\n"
            "Schema reminder: {title, subtitle, sections: [{heading, body, visual_cue}], "
            "cta, color_theme, layout_type}"
        )

        cache_key = f"gencache:{session_id}"
        validation_error_msg = ""
        last_error: Exception | None = None

        for attempt in range(MAX_RETRIES):
            attempt_prompt = user_prompt
            if validation_error_msg:
                attempt_prompt += (
                    "\n\nPrevious output failed validation. Fix it and return only corrected JSON.\n"
                    f"Validation error: {validation_error_msg}"
                )
            try:
                raw_response = self._call_claude(system_prompt=system_prompt, user_prompt=attempt_prompt)
                self._redis.setex(
                    cache_key,
                    REDIS_TTL_SECONDS,
                    json.dumps(
                        {"prompt": attempt_prompt, "response": raw_response},
                        ensure_ascii=False,
                    ),
                )

                parsed = json.loads(raw_response)
                content = InfographicContent(**parsed)

                store = EmbeddingStore(session_id=session_id)
                report = self._validator.validate(content=content, nodes=corpus_nodes, store=store)
                if not report["passed"]:
                    raise ValueError("; ".join(report["warnings"]))
                return content
            except (json.JSONDecodeError, ValidationError, ValueError, RuntimeError) as exc:
                last_error = exc
                validation_error_msg = str(exc)
                if attempt == MAX_RETRIES - 1:
                    break

        raise ValueError(
            f"Failed to generate valid infographic content after {MAX_RETRIES} attempts: {last_error}"
        )
