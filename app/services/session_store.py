"""Redis-backed session state with an in-memory fakeredis fallback."""

from __future__ import annotations

import json
import logging
from typing import Any

import redis

from app.models.schemas import SessionSnapshot
from app.services.config import get_settings

LOGGER = logging.getLogger(__name__)
SESSION_TTL_SECONDS = 6 * 60 * 60


class SessionStore:
    def __init__(self) -> None:
        settings = get_settings()
        self._memory: dict[str, str] = {}
        try:
            client = redis.from_url(settings.redis_url, socket_connect_timeout=0.25)
            client.ping()
            self._redis = client
            self.backend_name = "redis"
        except Exception as exc:
            LOGGER.warning("Redis unavailable, using in-memory session state: %s", exc)
            try:
                import fakeredis

                self._redis = fakeredis.FakeRedis()
                self.backend_name = "fakeredis"
            except Exception:
                self._redis = None
                self.backend_name = "memory"

    @staticmethod
    def _key(session_id: str) -> str:
        return f"session:{session_id}"

    def save(self, snapshot: SessionSnapshot) -> None:
        value = snapshot.model_dump_json()
        key = self._key(snapshot.session_id)
        if self._redis is None:
            self._memory[key] = value
        else:
            self._redis.setex(key, SESSION_TTL_SECONDS, value)

    def load(self, session_id: str) -> SessionSnapshot | None:
        key = self._key(session_id)
        raw: Any = self._memory.get(key) if self._redis is None else self._redis.get(key)
        if raw is None:
            return None
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        return SessionSnapshot.model_validate(json.loads(raw))

    def create(self, session_id: str) -> SessionSnapshot:
        snapshot = SessionSnapshot(session_id=session_id)
        self.save(snapshot)
        return snapshot
