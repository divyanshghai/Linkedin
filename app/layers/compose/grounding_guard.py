import json
import re
from urllib import error, request

from pydantic import BaseModel, ValidationError

from app.models.theme import GroundedPointerResult, GroundingIssue, TopicPointer
from app.utils.settings import get_settings

ANTHROPIC_API_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_MODEL = "claude-3-5-sonnet-20241022"
GROUNDING_SYSTEM_PROMPT = """
You are a strict grounding judge.
Task: check whether each claim is directly traceable to at least one provided source node.
Rules:
1) Mark claim supported=true only if evidence is explicit in a source excerpt.
2) If no explicit evidence, supported=false.
3) Do not infer, generalize, or use outside knowledge.
4) Return ONLY valid JSON:
{
  "claim_results": [
    {
      "claim": "string",
      "supported": true|false,
      "reason": "short explanation"
    }
  ]
}
""".strip()


class _ClaimResult(BaseModel):
    claim: str
    supported: bool
    reason: str


class _ClaimPayload(BaseModel):
    claim_results: list[_ClaimResult]


class GroundingGuard:
    def __init__(self) -> None:
        settings = get_settings()
        if not settings.anthropic_api_key:
            raise ValueError(
                "Missing Anthropic API key. Set `ANTHROPIC_API_KEY` in environment."
            )
        self._anthropic_api_key = settings.anthropic_api_key

    @staticmethod
    def _split_claims(text: str) -> list[str]:
        chunks = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
        return [claim.strip(" -\t") for claim in chunks if claim.strip(" -\t")]

    def _judge_claims(self, claims: list[str], source_context: str) -> _ClaimPayload:
        payload = {
            "model": ANTHROPIC_MODEL,
            "max_tokens": 1200,
            "system": GROUNDING_SYSTEM_PROMPT,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                "Claims to validate:\n"
                                f"{json.dumps(claims, ensure_ascii=True)}\n\n"
                                "Source nodes:\n"
                                f"{source_context}"
                            ),
                        }
                    ],
                }
            ],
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

        decoded = json.loads(body)
        raw_text = "\n".join(
            block.get("text", "")
            for block in decoded.get("content", [])
            if block.get("type") == "text"
        ).strip()
        cleaned = raw_text.removeprefix("```json").removeprefix("```").removesuffix("```")
        try:
            return _ClaimPayload.model_validate(json.loads(cleaned.strip()))
        except (json.JSONDecodeError, ValidationError) as exc:
            raise ValueError(f"Invalid grounding-judge response: {raw_text}") from exc

    def cleanse_pointer(self, pointer: TopicPointer) -> GroundedPointerResult:
        claims = self._split_claims(pointer.rationale)
        if not claims:
            return GroundedPointerResult(
                pointer=TopicPointer(
                    topic=pointer.topic,
                    rationale="",
                    relevance_score=pointer.relevance_score,
                    citations=pointer.citations,
                ),
                hallucinated_claims=[],
            )

        source_context = "\n".join(
            (
                f"[{citation.citation_id}] source={citation.source_image} "
                f"section={citation.section_index} :: {citation.excerpt}"
            )
            for citation in pointer.citations
        )

        judged = self._judge_claims(claims=claims, source_context=source_context)
        supported_claims: list[str] = []
        hallucinated: list[GroundingIssue] = []
        for result in judged.claim_results:
            if result.supported:
                supported_claims.append(result.claim)
            else:
                hallucinated.append(GroundingIssue(claim=result.claim, reason=result.reason))

        cleaned_rationale = " ".join(supported_claims).strip()
        if not cleaned_rationale:
            cleaned_rationale = "No grounded claims remain after verification."

        cleaned_pointer = TopicPointer(
            topic=pointer.topic,
            rationale=cleaned_rationale,
            relevance_score=pointer.relevance_score,
            citations=pointer.citations,
        )
        return GroundedPointerResult(
            pointer=cleaned_pointer,
            hallucinated_claims=hallucinated,
        )

    def cleanse_pointers(self, pointers: list[TopicPointer]) -> list[GroundedPointerResult]:
        return [self.cleanse_pointer(pointer) for pointer in pointers]
