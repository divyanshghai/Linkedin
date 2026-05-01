import hashlib
import json
import math
import re
from typing import Any
from urllib import error, request

import cohere
import redis
from llama_index.core.schema import TextNode
from pydantic import BaseModel, Field, ValidationError

from app.models.infographic import StyleFingerprint
from app.models.theme import TopicPointer
from app.utils.settings import get_settings

ANTHROPIC_API_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_MODEL = "claude-3-5-sonnet-20241022"
MAX_VALIDATION_RETRIES = 3
REDIS_TTL_SECONDS = 3600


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


class HallucinationFlag(BaseModel):
    claim: str = Field(..., min_length=1)
    max_similarity: float = Field(..., ge=0.0, le=1.0)


class ValidationReport(BaseModel):
    passed: bool
    hallucinated_claims: list[HallucinationFlag] = Field(default_factory=list)


class OutputValidator:
    def __init__(self, cohere_api_key: str, support_threshold: float = 0.6) -> None:
        self._cohere = cohere.Client(api_key=cohere_api_key)
        self._support_threshold = support_threshold

    @staticmethod
    def _split_claims(text: str) -> list[str]:
        return [
            claim.strip(" -\t")
            for claim in re.split(r"(?<=[.!?])\s+|\n+", text.strip())
            if claim.strip(" -\t")
        ]

    @staticmethod
    def _cosine_similarity(a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a))
        nb = math.sqrt(sum(y * y for y in b))
        if na == 0 or nb == 0:
            return 0.0
        return dot / (na * nb)

    def _embed_texts(self, texts: list[str], input_type: str) -> list[list[float]]:
        response = self._cohere.embed(
            texts=texts,
            model="embed-v3.0",
            input_type=input_type,
            embedding_types=["float"],
        )
        embeddings = getattr(response, "embeddings", None)
        if hasattr(embeddings, "float"):
            return embeddings.float
        if isinstance(embeddings, list):
            return embeddings
        raise RuntimeError("Unexpected embedding format from Cohere.")

    def validate(
        self, content: InfographicContent, corpus_nodes: list[TextNode]
    ) -> ValidationReport:
        claims: list[str] = []
        for section in content.sections:
            claims.extend(self._split_claims(section.body))

        corpus_texts = [node.text.strip() for node in corpus_nodes if node.text.strip()]
        if not claims or not corpus_texts:
            return ValidationReport(passed=True, hallucinated_claims=[])

        claim_embeddings = self._embed_texts(claims, input_type="search_query")
        corpus_embeddings = self._embed_texts(corpus_texts, input_type="search_document")

        hallucinated: list[HallucinationFlag] = []
        for claim, claim_embedding in zip(claims, claim_embeddings):
            max_similarity = max(
                self._cosine_similarity(claim_embedding, node_embedding)
                for node_embedding in corpus_embeddings
            )
            if max_similarity < self._support_threshold:
                hallucinated.append(
                    HallucinationFlag(claim=claim, max_similarity=max_similarity)
                )

        return ValidationReport(
            passed=len(hallucinated) == 0,
            hallucinated_claims=hallucinated,
        )


class GenerationLayer:
    def __init__(self) -> None:
        settings = get_settings()
        if not settings.anthropic_api_key:
            raise ValueError(
                "Missing Anthropic API key. Set `ANTHROPIC_API_KEY` in environment."
            )
        if not settings.cohere_api_key:
            raise ValueError("Missing Cohere API key. Set `COHERE_API_KEY` in environment.")
        self._anthropic_api_key = settings.anthropic_api_key
        self._output_validator = OutputValidator(cohere_api_key=settings.cohere_api_key)
        self._redis = redis.Redis.from_url(settings.redis_url, decode_responses=True)

    @staticmethod
    def _cache_key(session_id: str, prompt: str) -> str:
        prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        return f"generation_layer:{session_id}:{prompt_hash}"

    @staticmethod
    def _build_context_prompt(
        pointers: list[TopicPointer], style_fingerprint: StyleFingerprint
    ) -> tuple[str, list[TextNode]]:
        corpus_nodes: list[TextNode] = []
        pointer_blocks: list[str] = []
        for idx, pointer in enumerate(pointers, start=1):
            citation_lines = []
            for citation in pointer.citations:
                node = (
                    f"[{citation.citation_id}] {citation.excerpt} "
                    f"(source_image={citation.source_image}, section={citation.section_index})"
                )
                corpus_nodes.append(
                    TextNode(
                        text=citation.excerpt,
                        metadata={
                            "citation_id": citation.citation_id,
                            "source_image": citation.source_image,
                            "section_index": citation.section_index,
                        },
                    )
                )
                citation_lines.append(node)

            block = (
                f"Pointer {idx}: {pointer.topic}\n"
                f"Rationale: {pointer.rationale}\n"
                "Evidence:\n"
                f"{chr(10).join(citation_lines) if citation_lines else '- No citations'}"
            )
            pointer_blocks.append(block)

        corpus_context = "\n\n".join(pointer_blocks)
        budget_instruction = (
            "Prompt budget policy:\n"
            "- Spend ~80% of the context tokens on retrieved corpus evidence so the plan stays grounded.\n"
            "- Spend ~20% on generative synthesis (flow, framing, and narrative polish).\n"
            "# The 80/20 split reduces hallucinations while preserving enough creativity for compelling copy."
        )
        style_context = (
            "Style fingerprint:\n"
            f"- font_style: {style_fingerprint.font_style}\n"
            f"- color_palette_feel: {style_fingerprint.color_palette_feel}\n"
            f"- spacing_density: {style_fingerprint.spacing_density}"
        )

        prompt = (
            "Create a LinkedIn infographic content plan from the evidence.\n"
            "Return ONLY valid JSON with this exact shape:\n"
            "{\n"
            '  "title": "string",\n'
            '  "subtitle": "string",\n'
            '  "sections": [\n'
            '    {"heading": "string", "body": "string", "visual_cue": "string"}\n'
            "  ],\n"
            '  "cta": "string",\n'
            '  "color_theme": "string",\n'
            '  "layout_type": "string"\n'
            "}\n\n"
            "Generate exactly one section per pointer.\n\n"
            f"{budget_instruction}\n\n"
            f"{style_context}\n\n"
            "Retrieved corpus evidence:\n"
            f"{corpus_context}"
        )
        return prompt, corpus_nodes

    def _call_claude_sonnet(self, prompt: str) -> str:
        payload = {
            "model": ANTHROPIC_MODEL,
            "max_tokens": 1400,
            "system": (
                "You are a precise infographic planner. "
                "Return only JSON. Do not include markdown."
            ),
            "messages": [{"role": "user", "content": [{"type": "text", "text": prompt}]}],
        }
        req = request.Request(
            ANTHROPIC_API_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "content-type": "application/json",
                "x-api-key": self._anthropic_api_key,
                "anthropic-version": "2023-06-01",
            },
            method="POST",
        )
        try:
            with request.urlopen(req, timeout=60) as resp:
                body = resp.read().decode("utf-8")
        except error.HTTPError as exc:
            err = exc.read().decode("utf-8", errors="ignore")
            raise RuntimeError(f"Anthropic API error {exc.code}: {err}") from exc
        except error.URLError as exc:
            raise RuntimeError(f"Anthropic API connection failed: {exc}") from exc

        parsed = json.loads(body)
        text = "\n".join(
            block.get("text", "")
            for block in parsed.get("content", [])
            if block.get("type") == "text"
        ).strip()
        if not text:
            raise RuntimeError("Anthropic API returned no text content.")
        return text.removeprefix("```json").removeprefix("```").removesuffix("```").strip()

    def _validate_and_check_output(
        self, raw_response: str, pointers: list[TopicPointer], corpus_nodes: list[TextNode]
    ) -> InfographicContent:
        try:
            content = InfographicContent.model_validate_json(raw_response)
        except ValidationError as exc:
            raise ValueError(f"Invalid infographic plan schema: {exc}") from exc
        if len(content.sections) != len(pointers):
            raise ValueError(
                "Section count mismatch: generated sections must equal pointer count."
            )
        report = self._output_validator.validate(content=content, corpus_nodes=corpus_nodes)
        if not report.passed:
            examples = [item.claim for item in report.hallucinated_claims[:3]]
            raise ValueError(
                "Detected unsupported claims in generated plan: "
                f"{examples}"
            )
        return content

    def generate_infographic_content(
        self, session_id: str, pointers: list[TopicPointer], style_fingerprint: dict[str, Any]
    ) -> dict[str, Any]:
        style = StyleFingerprint.model_validate(style_fingerprint)
        prompt, corpus_nodes = self._build_context_prompt(
            pointers=pointers, style_fingerprint=style
        )
        cache_key = self._cache_key(session_id=session_id, prompt=prompt)

        cached = self._redis.get(cache_key)
        if cached:
            cache_payload = json.loads(cached)
            cached_response = str(cache_payload.get("response", ""))
            if cached_response:
                try:
                    plan = self._validate_and_check_output(
                        raw_response=cached_response,
                        pointers=pointers,
                        corpus_nodes=corpus_nodes,
                    )
                    return plan.model_dump()
                except ValueError:
                    pass

        last_error: Exception | None = None
        for _ in range(MAX_VALIDATION_RETRIES):
            raw_response = self._call_claude_sonnet(prompt)
            self._redis.setex(
                cache_key,
                REDIS_TTL_SECONDS,
                json.dumps({"prompt": prompt, "response": raw_response}, ensure_ascii=True),
            )
            try:
                plan = self._validate_and_check_output(
                    raw_response=raw_response,
                    pointers=pointers,
                    corpus_nodes=corpus_nodes,
                )
                return plan.model_dump()
            except ValueError as exc:
                last_error = exc

        raise ValueError(
            "Failed to generate a valid infographic plan after "
            f"{MAX_VALIDATION_RETRIES} attempts: {last_error}"
        )
