"""Layer 7: Human-in-the-Loop."""

from __future__ import annotations

import json
import os
from copy import deepcopy
from typing import Any, Literal
from uuid import uuid4

import redis
from anthropic import Anthropic
from fastapi import HTTPException
from pydantic import BaseModel, Field

from app.models.theme import TopicPointer

ANTHROPIC_MODEL = "claude-3-5-sonnet-20241022"
SESSION_TTL_SECONDS = 2 * 60 * 60


class FeedbackPayload(BaseModel):
    action: Literal["approve", "reject", "modify", "add"]
    pointer_id: str | None = None
    new_text: str | None = None


class OriginalVsModified(BaseModel):
    original: list[dict[str, Any]] = Field(default_factory=list)
    modified: list[dict[str, Any]] = Field(default_factory=list)
    round_number: int = 0
    locked: bool = False
    conflicts: list[dict[str, Any]] = Field(default_factory=list)


def _strip_code_fences(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.removeprefix("```json").removeprefix("```").strip()
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3].strip()
    return cleaned


def _anthropic_json(system_prompt: str, user_prompt: str) -> Any:
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise ValueError("Missing Anthropic API key. Set `ANTHROPIC_API_KEY` in environment.")

    client = Anthropic(api_key=api_key)
    response = client.messages.create(
        model=ANTHROPIC_MODEL,
        max_tokens=500,
        system=system_prompt,
        messages=[{"role": "user", "content": user_prompt}],
    )
    raw_text = "".join(
        block.text for block in response.content if getattr(block, "type", None) == "text"
    ).strip()
    return json.loads(_strip_code_fences(raw_text))


def is_on_topic(text: str) -> bool:
    payload = _anthropic_json(
        system_prompt=(
            "You validate LinkedIn infographic feedback. Return ONLY JSON: "
            "{verdict: on_topic} or {verdict: off_topic, reason: str}"
        ),
        user_prompt=text,
    )
    return str(payload.get("verdict", "")).strip().lower() == "on_topic"


def detect_style_conflicts(pointers: list) -> list:
    payload = _anthropic_json(
        system_prompt=(
            "Check these topic pointers for contradictory style/tone instructions. "
            "Return ONLY JSON array of {pointer_a_id, pointer_b_id, conflict_reason}. "
            "Empty array if none."
        ),
        user_prompt=json.dumps(pointers, ensure_ascii=False),
    )
    if isinstance(payload, list):
        return payload
    return []


class HumanInTheLoopManager:
    def __init__(self) -> None:
        self.redis = redis.from_url(os.getenv("REDIS_URL", "redis://localhost:6379"))

    @staticmethod
    def _key(session_id: str) -> str:
        return f"hitl:{session_id}"

    @staticmethod
    def _pointer_to_state_dict(pointer: TopicPointer) -> dict[str, Any]:
        dumped = pointer.model_dump()
        return {
            "id": dumped.get("id") or uuid4().hex,
            "title": dumped.get("topic", ""),
            "description": dumped.get("rationale", ""),
            "rank_score": float(dumped.get("relevance_score", 0.0)),
            "source_citations": [
                citation.get("source_image", "")
                for citation in dumped.get("citations", [])
                if isinstance(citation, dict)
            ],
            "approved": False,
        }

    def init_session(self, session_id, pointers: list[TopicPointer]):
        serialized_pointers = [self._pointer_to_state_dict(pointer) for pointer in pointers]
        state = {
            "pointers": serialized_pointers,
            "round_number": 0,
            "locked": False,
        }
        self.redis.setex(self._key(session_id), SESSION_TTL_SECONDS, json.dumps(state))

    def _load_state(self, session_id: str) -> dict[str, Any]:
        raw = self.redis.get(self._key(session_id))
        if not raw:
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        return json.loads(raw)

    def _save_state(self, session_id: str, state: dict[str, Any]) -> None:
        self.redis.setex(self._key(session_id), SESSION_TTL_SECONDS, json.dumps(state))

    def get_state(self, session_id) -> OriginalVsModified:
        state = self._load_state(session_id)
        pointers = state.get("pointers", [])
        return OriginalVsModified(
            original=deepcopy(pointers),
            modified=pointers,
            round_number=int(state.get("round_number", 0)),
            locked=bool(state.get("locked", False)),
            conflicts=[],
        )

    def apply_feedback(self, session_id, feedback: FeedbackPayload) -> dict:
        state = self._load_state(session_id)
        if state.get("locked"):
            raise HTTPException(status_code=400, detail="Pointers are locked for this session.")
        if int(state.get("round_number", 0)) >= 10:
            raise HTTPException(status_code=400, detail="Maximum HITL rounds (10) exceeded.")

        original = deepcopy(state.get("pointers", []))
        modified = state.get("pointers", [])

        if feedback.action in {"modify", "add"}:
            if not feedback.new_text:
                raise HTTPException(
                    status_code=400, detail="`new_text` is required for modify/add actions."
                )
            if not is_on_topic(feedback.new_text):
                return {
                    "status": "rejected",
                    "reason": "off_topic",
                    "warning": "Feedback text was classified as off-topic.",
                }

        if feedback.action == "approve":
            if not feedback.pointer_id:
                raise HTTPException(status_code=400, detail="`pointer_id` is required to approve.")
            matched = False
            for pointer in modified:
                if pointer.get("id") == feedback.pointer_id:
                    pointer["approved"] = True
                    matched = True
                    break
            if not matched:
                raise HTTPException(status_code=400, detail="Pointer ID not found.")

        elif feedback.action == "reject":
            if not feedback.pointer_id:
                raise HTTPException(status_code=400, detail="`pointer_id` is required to reject.")
            filtered = [pointer for pointer in modified if pointer.get("id") != feedback.pointer_id]
            if len(filtered) == len(modified):
                raise HTTPException(status_code=400, detail="Pointer ID not found.")
            state["pointers"] = filtered
            modified = state["pointers"]

        elif feedback.action == "modify":
            if not feedback.pointer_id:
                raise HTTPException(status_code=400, detail="`pointer_id` is required to modify.")
            matched = False
            for pointer in modified:
                if pointer.get("id") == feedback.pointer_id:
                    pointer["description"] = feedback.new_text
                    matched = True
                    break
            if not matched:
                raise HTTPException(status_code=400, detail="Pointer ID not found.")

        elif feedback.action == "add":
            modified.append(
                {
                    "id": str(uuid4()),
                    "title": "User-added pointer",
                    "description": feedback.new_text,
                    "source_citations": [],
                    "rank_score": 0.5,
                    "approved": False,
                }
            )

        conflicts = detect_style_conflicts(modified)
        state["round_number"] = int(state.get("round_number", 0)) + 1
        state["pointers"] = modified
        self._save_state(session_id, state)

        return {
            "original": original,
            "modified": modified,
            "round_number": state["round_number"],
            "conflicts": conflicts,
        }

    def lock_pointers(self, session_id):
        state = self._load_state(session_id)
        state["locked"] = True
        self._save_state(session_id, state)
