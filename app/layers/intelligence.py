"""Layer 6: Intelligence."""

from __future__ import annotations

import json
import math
import uuid

import cohere
from anthropic import Anthropic
from pydantic import BaseModel, ValidationError

from app.layers.embeddings import EmbeddingStore, hyde_rewrite
from app.models.theme import CorpusAnalysis, SourceCitation, TopicPointer
from app.utils.settings import get_settings

ANTHROPIC_MODEL = "claude-3-5-sonnet-20241022"


class _CorpusPayload(BaseModel):
    covered_themes: list[str]
    content_gaps: list[str]
    dominant_layout: str
    dominant_tone: str


class _PointerDraft(BaseModel):
    id: str
    title: str
    description: str
    source_citations: list[str]
    rank_score: float


class ThemeAnalyzer:
    def __init__(self, session_id: str = "default"):
        settings = get_settings()
        if not settings.anthropic_api_key:
            raise ValueError("Missing Anthropic API key. Set `ANTHROPIC_API_KEY` in environment.")
        if not settings.cohere_api_key:
            raise ValueError("Missing Cohere API key. Set `COHERE_API_KEY` in environment.")

        self.session_id = session_id
        self._anthropic = Anthropic(api_key=settings.anthropic_api_key)
        self._cohere = cohere.Client(api_key=settings.cohere_api_key)

    def analyze_corpus(self, nodes: list) -> CorpusAnalysis:
        corpus_text = "\n\n".join(getattr(node, "text", "") for node in nodes).strip()
        corpus_text = corpus_text[:4000]

        response = self._anthropic.messages.create(
            model=ANTHROPIC_MODEL,
            max_tokens=800,
            messages=[
                {
                    "role": "user",
                    "content": (
                        "Analyze these LinkedIn infographic excerpts. Return ONLY JSON: "
                        "{covered_themes: [str], content_gaps: [str], dominant_layout: str, "
                        "dominant_tone: str}\n\n"
                        f"{corpus_text}"
                    ),
                }
            ],
        )
        raw_text = "".join(
            block.text for block in response.content if getattr(block, "type", None) == "text"
        ).strip()
        cleaned = raw_text.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        payload = _CorpusPayload.model_validate(json.loads(cleaned))

        citations: list[SourceCitation] = []
        for index, node in enumerate(nodes, start=1):
            meta = getattr(node, "metadata", {}) or {}
            excerpt = getattr(node, "text", "").strip().replace("\n", " ")
            if len(excerpt) > 220:
                excerpt = f"{excerpt[:217]}..."
            citations.append(
                SourceCitation(
                    citation_id=f"C{index}",
                    source_image=str(meta.get("source_image", "unknown")),
                    section_index=int(meta.get("section_index", 0)),
                    excerpt=excerpt or "No excerpt available.",
                )
            )

        return CorpusAnalysis(
            session_id=self.session_id,
            covered_themes=payload.covered_themes,
            content_gaps=payload.content_gaps,
            source_citations=citations,
        )

    def suggest_topics(
        self,
        analysis: CorpusAnalysis,
        store: EmbeddingStore,
        top_k=8,
    ) -> list[TopicPointer]:
        top_k = min(int(top_k), 8)
        retrieval_blocks: list[str] = []

        for gap in analysis.content_gaps:
            rewritten = hyde_rewrite(gap)
            retrieved = store.hybrid_search(rewritten, top_k=3)
            for item in retrieved:
                text = str(item.get("text", "")).strip()
                source_image = str((item.get("metadata") or {}).get("source_image", "unknown"))
                retrieval_blocks.append(f"[source={source_image}] {text}")

        corpus_context = "\n".join(retrieval_blocks)[:6000]
        response = self._anthropic.messages.create(
            model=ANTHROPIC_MODEL,
            max_tokens=1400,
            messages=[
                {
                    "role": "user",
                    "content": (
                        f"Generate {top_k} LinkedIn topic pointer suggestions not yet covered. "
                        "Each must be grounded in the provided corpus excerpts. Return ONLY JSON "
                        "array: [{id: uuid, title, description, source_citations: [source_image "
                        "paths], rank_score: 0.0-1.0}]\n\n"
                        f"Gaps: {analysis.content_gaps}\n\n"
                        f"Retrieved excerpts:\n{corpus_context}"
                    ),
                }
            ],
        )

        raw_text = "".join(
            block.text for block in response.content if getattr(block, "type", None) == "text"
        ).strip()
        cleaned = raw_text.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        parsed = json.loads(cleaned)
        drafts = [_PointerDraft.model_validate(item) for item in parsed]

        pointers: list[TopicPointer] = []
        for draft in drafts:
            citations = [
                SourceCitation(
                    citation_id=f"S-{uuid.uuid4().hex[:8]}",
                    source_image=path,
                    section_index=0,
                    excerpt="Grounded source path provided by retrieval context.",
                )
                for path in draft.source_citations
            ]
            pointers.append(
                TopicPointer(
                    topic=draft.title,
                    rationale=draft.description,
                    relevance_score=max(0.0, min(float(draft.rank_score), 1.0)),
                    citations=citations,
                )
            )

        return pointers

    def rerank_pointers(self, pointers: list, store: EmbeddingStore) -> list:
        if not pointers:
            return []

        documents = [getattr(pointer, "rationale", "") for pointer in pointers]
        rerank_response = self._cohere.rerank(
            model="rerank-english-v3.0",
            query="most valuable LinkedIn topic not yet covered",
            documents=documents,
            top_n=len(documents),
        )

        scored: list[TopicPointer] = []
        for result in getattr(rerank_response, "results", []) or []:
            idx = int(getattr(result, "index", -1))
            if idx < 0 or idx >= len(pointers):
                continue
            pointer = pointers[idx]
            pointer.relevance_score = max(
                0.0, min(1.0, float(getattr(result, "relevance_score", 0.0)))
            )
            scored.append(pointer)

        scored.sort(key=lambda item: item.relevance_score, reverse=True)
        return scored

    @staticmethod
    def _cosine_similarity(a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(y * y for y in b))
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return dot / (norm_a * norm_b)

    def dedup_pointers(self, pointers: list, store: EmbeddingStore, threshold=0.85) -> list:
        if not pointers:
            return []

        descriptions = [getattr(pointer, "rationale", "") for pointer in pointers]
        response = self._cohere.embed(
            texts=descriptions,
            model="embed-english-v3.0",
            input_type="search_document",
        )
        embeddings = getattr(response, "embeddings", None)
        if hasattr(embeddings, "float") and embeddings.float is not None:
            vectors = embeddings.float
        elif isinstance(embeddings, list):
            vectors = embeddings
        else:
            raise RuntimeError("Unexpected embedding format from Cohere.")

        keep = [True] * len(pointers)
        for i in range(len(pointers)):
            if not keep[i]:
                continue
            for j in range(i + 1, len(pointers)):
                if not keep[j]:
                    continue
                similarity = self._cosine_similarity(vectors[i], vectors[j])
                if similarity <= threshold:
                    continue
                score_i = float(getattr(pointers[i], "relevance_score", 0.0))
                score_j = float(getattr(pointers[j], "relevance_score", 0.0))
                if score_i >= score_j:
                    keep[j] = False
                else:
                    keep[i] = False
                    break

        deduped = [pointer for pointer, ok in zip(pointers, keep) if ok]
        deduped.sort(key=lambda item: getattr(item, "relevance_score", 0.0), reverse=True)
        return deduped[:8]


class GroundingGuard:
    def __init__(self):
        settings = get_settings()
        if not settings.cohere_api_key:
            raise ValueError("Missing Cohere API key. Set `COHERE_API_KEY` in environment.")
        self._cohere = cohere.Client(api_key=settings.cohere_api_key)

    @staticmethod
    def _split_sentences(text: str) -> list[str]:
        raw = (
            text.replace("!", ".")
            .replace("?", ".")
            .replace("\n", " ")
            .split(".")
        )
        return [item.strip() for item in raw if item.strip()]

    @staticmethod
    def _cosine_similarity(a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(y * y for y in b))
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return dot / (norm_a * norm_b)

    def validate(self, pointer: TopicPointer, nodes: list) -> TopicPointer:
        description = getattr(pointer, "rationale", "")
        sentences = self._split_sentences(description)
        node_texts = [getattr(node, "text", "") for node in nodes if getattr(node, "text", "")]
        if not sentences or not node_texts:
            pointer.rationale = "[ungrounded]"
            return pointer

        sent_resp = self._cohere.embed(
            texts=sentences,
            model="embed-english-v3.0",
            input_type="search_query",
        )
        node_resp = self._cohere.embed(
            texts=node_texts,
            model="embed-english-v3.0",
            input_type="search_document",
        )

        sent_embeddings = getattr(sent_resp, "embeddings", None)
        node_embeddings = getattr(node_resp, "embeddings", None)

        if hasattr(sent_embeddings, "float") and sent_embeddings.float is not None:
            sent_vectors = sent_embeddings.float
        elif isinstance(sent_embeddings, list):
            sent_vectors = sent_embeddings
        else:
            raise RuntimeError("Unexpected sentence embedding format from Cohere.")

        if hasattr(node_embeddings, "float") and node_embeddings.float is not None:
            node_vectors = node_embeddings.float
        elif isinstance(node_embeddings, list):
            node_vectors = node_embeddings
        else:
            raise RuntimeError("Unexpected node embedding format from Cohere.")

        all_below_threshold = True
        for sentence_vector in sent_vectors:
            best = max(
                (self._cosine_similarity(sentence_vector, node_vector) for node_vector in node_vectors),
                default=0.0,
            )
            if best >= 0.6:
                all_below_threshold = False
                break

        if all_below_threshold:
            pointer.rationale = "[ungrounded]"
        return pointer
