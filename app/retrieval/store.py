"""Embedding and retrieval layer with Cohere/Chroma when configured."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import cohere

from app.models.schemas import CorpusAnalysis
from app.services.config import get_settings


def _hash_embedding(text: str, dimensions: int = 64) -> list[float]:
    vector = [0.0] * dimensions
    for token in text.lower().split():
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        index = digest[0] % dimensions
        vector[index] += 1.0 + digest[1] / 255.0
    norm = math.sqrt(sum(value * value for value in vector)) or 1.0
    return [value / norm for value in vector]


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b)) / (
        (math.sqrt(sum(x * x for x in a)) or 1.0) * (math.sqrt(sum(y * y for y in b)) or 1.0)
    )


@dataclass
class RetrievalHit:
    text: str
    source: str
    score: float


class EmbeddingIndex:
    def __init__(self, session_id: str) -> None:
        self.session_id = session_id
        self.settings = get_settings()
        self.documents: list[str] = []
        self.sources: list[str] = []
        self.embeddings: list[list[float]] = []
        self._cohere = cohere.Client(self.settings.cohere_api_key) if self.settings.cohere_api_key else None
        self._collection = None
        if self.settings.enable_chroma:
            try:
                import chromadb

                client = chromadb.PersistentClient(path=str(self.settings.chroma_path))
                self._collection = client.get_or_create_collection(f"infographic_{session_id}")
            except Exception:
                self._collection = None

    def _embed(self, texts: list[str], input_type: str) -> list[list[float]]:
        if self._cohere:
            response = self._cohere.embed(
                texts=texts,
                model="embed-english-v3.0",
                input_type=input_type,
            )
            embeddings = getattr(response, "embeddings", None)
            if hasattr(embeddings, "float") and embeddings.float is not None:
                return embeddings.float
            if isinstance(embeddings, list):
                return embeddings
        return [_hash_embedding(text) for text in texts]

    def build_from_analysis(self, analysis: CorpusAnalysis) -> None:
        rows: list[tuple[str, str]] = []
        for extraction in analysis.extractions:
            rows.append((extraction.title, extraction.source_path))
            for section in extraction.sections:
                rows.append(
                    (
                        f"{section.heading}. {' '.join(section.bullets)} {' '.join(section.callouts)}",
                        extraction.source_path,
                    )
                )
        self.documents = [row[0] for row in rows if row[0].strip()]
        self.sources = [row[1] for row in rows if row[0].strip()]
        self.embeddings = self._embed(self.documents, "search_document") if self.documents else []

        if self._collection and self.documents:
            ids = [f"{self.session_id}_{index}" for index in range(len(self.documents))]
            metadatas = [{"source": source} for source in self.sources]
            self._collection.upsert(
                ids=ids,
                documents=self.documents,
                embeddings=self.embeddings,
                metadatas=metadatas,
            )

    def search(self, query: str, top_k: int = 5) -> list[RetrievalHit]:
        if not self.documents:
            return []
        query_vector = self._embed([query], "search_query")[0]
        scored = [
            RetrievalHit(text=document, source=source, score=cosine(query_vector, vector))
            for document, source, vector in zip(self.documents, self.sources, self.embeddings)
        ]
        return sorted(scored, key=lambda hit: hit.score, reverse=True)[:top_k]
