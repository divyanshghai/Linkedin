import json
import math
from urllib import error, request

import chromadb
import cohere
from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.schema import NodeWithScore, TextNode
from llama_index.vector_stores.chroma import ChromaVectorStore
from pydantic import BaseModel, ValidationError

from app.models.theme import CorpusAnalysis, SourceCitation, TopicPointer
from app.utils.settings import get_settings

ANTHROPIC_API_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_MODEL = "claude-3-5-sonnet-20241022"


class _GapPayload(BaseModel):
    covered_themes: list[str]
    content_gaps: list[str]


class _TopicDraft(BaseModel):
    topic: str
    rationale: str
    relevance_score: float
    citation_ids: list[str]


class _TopicPayload(BaseModel):
    topic_pointers: list[_TopicDraft]


class ThemeAnalyzer:
    def __init__(self, session_id: str, persist_root: str = "/tmp/chroma_sessions") -> None:
        settings = get_settings()
        if not settings.cohere_api_key:
            raise ValueError("Missing Cohere API key. Set `COHERE_API_KEY` in environment.")
        if not settings.anthropic_api_key:
            raise ValueError(
                "Missing Anthropic API key. Set `ANTHROPIC_API_KEY` in environment."
            )

        self.session_id = session_id
        self.persist_root = persist_root
        self._cohere = cohere.Client(api_key=settings.cohere_api_key)
        self._anthropic_api_key = settings.anthropic_api_key
        self._client = chromadb.PersistentClient(path=f"{persist_root}/{session_id}")
        self._collection = self._client.get_or_create_collection(name=session_id)

    def _call_anthropic_json(self, system_prompt: str, user_prompt: str) -> dict:
        payload = {
            "model": ANTHROPIC_MODEL,
            "max_tokens": 1200,
            "system": system_prompt,
            "messages": [{"role": "user", "content": [{"type": "text", "text": user_prompt}]}],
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
            raise RuntimeError(f"Anthropic connection failed: {exc}") from exc

        parsed = json.loads(body)
        text = "\n".join(
            block.get("text", "")
            for block in parsed.get("content", [])
            if block.get("type") == "text"
        ).strip()
        text = text.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        return json.loads(text)

    @staticmethod
    def _node_key(node: TextNode) -> str:
        source = str((node.metadata or {}).get("source_image", ""))
        section = str((node.metadata or {}).get("section_index", ""))
        return f"{source}::{section}::{node.text[:120]}"

    @staticmethod
    def _extract_hint_query(node: TextNode) -> str:
        heading = node.text.splitlines()[0].strip() if node.text else ""
        return f"{heading} related strategy examples and missing angles"

    @staticmethod
    def _unwrap_retrieved(items: list[NodeWithScore]) -> list[TextNode]:
        nodes: list[TextNode] = []
        for item in items:
            if item.node:
                nodes.append(item.node)
        return nodes

    def _llamaindex_two_hop_retrieve(self, nodes: list[TextNode]) -> list[TextNode]:
        if not nodes:
            return []

        # Build a LlamaIndex index over the session-scoped Chroma collection.
        vector_store = ChromaVectorStore(chroma_collection=self._collection)
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        index = VectorStoreIndex(nodes=nodes, storage_context=storage_context)
        retriever = index.as_retriever(similarity_top_k=6)

        seed_queries = [
            "core themes and repeated concepts",
            "audience pain points and outcomes",
            "actionable strategic recommendations",
            "metrics and proof points",
        ]

        hop1: list[TextNode] = []
        for query in seed_queries:
            hop1.extend(self._unwrap_retrieved(retriever.retrieve(query)))

        retriever_2 = index.as_retriever(similarity_top_k=3)
        hop2: list[TextNode] = []
        for node in hop1:
            hint_query = self._extract_hint_query(node)
            hop2.extend(self._unwrap_retrieved(retriever_2.retrieve(hint_query)))

        deduped: dict[str, TextNode] = {}
        for node in [*hop1, *hop2]:
            deduped[self._node_key(node)] = node

        # Keep the collection scoped to this analysis session only.
        self._client.delete_collection(name=self.session_id)
        self._collection = self._client.get_or_create_collection(name=self.session_id)
        return list(deduped.values())

    @staticmethod
    def _to_citations(nodes: list[TextNode]) -> list[SourceCitation]:
        citations: list[SourceCitation] = []
        for idx, node in enumerate(nodes, start=1):
            metadata = node.metadata or {}
            excerpt = node.text.strip().replace("\n", " ")
            if len(excerpt) > 260:
                excerpt = f"{excerpt[:257]}..."
            citations.append(
                SourceCitation(
                    citation_id=f"C{idx}",
                    source_image=str(metadata.get("source_image", "unknown")),
                    section_index=int(metadata.get("section_index", 0)),
                    excerpt=excerpt or "No excerpt available.",
                )
            )
        return citations

    def analyze_corpus(self, nodes: list[TextNode]) -> CorpusAnalysis:
        retrieved_nodes = self._llamaindex_two_hop_retrieve(nodes)
        citations = self._to_citations(retrieved_nodes)

        if not citations:
            return CorpusAnalysis(
                session_id=self.session_id,
                covered_themes=[],
                content_gaps=["No retrievable content available in corpus."],
                source_citations=[],
            )

        corpus_context = "\n".join(
            f"[{c.citation_id}] image={c.source_image} section={c.section_index} :: {c.excerpt}"
            for c in citations
        )
        system_prompt = (
            "You are a research analyst. Return ONLY valid JSON with keys "
            "`covered_themes` and `content_gaps` as string lists."
        )
        user_prompt = (
            "Using the citation-backed corpus context, identify covered themes and meaningful "
            "content gaps for future infographic expansion.\n\n"
            f"{corpus_context}"
        )

        payload = self._call_anthropic_json(system_prompt, user_prompt)
        try:
            parsed = _GapPayload.model_validate(payload)
        except ValidationError as exc:
            raise ValueError(f"Invalid corpus analysis payload: {exc}") from exc

        return CorpusAnalysis(
            session_id=self.session_id,
            covered_themes=parsed.covered_themes,
            content_gaps=parsed.content_gaps,
            source_citations=citations,
        )

    def _embed_text(self, text: str) -> list[float]:
        response = self._cohere.embed(
            texts=[text],
            model="embed-v3.0",
            input_type="search_document",
            embedding_types=["float"],
        )
        embeddings = getattr(response, "embeddings", None)
        if hasattr(embeddings, "float"):
            return embeddings.float[0]
        if isinstance(embeddings, list):
            return embeddings[0]
        raise RuntimeError("Unexpected embedding format from Cohere.")

    def _rerank_pointers(
        self, pointers: list[TopicPointer], query: str
    ) -> list[tuple[TopicPointer, float]]:
        if not pointers:
            return []

        documents = [f"{p.topic}\n{p.rationale}" for p in pointers]
        response = self._cohere.rerank(
            model="rerank-v3.5",
            query=query,
            documents=documents,
            top_n=len(documents),
        )

        scored: list[tuple[TopicPointer, float]] = []
        for item in getattr(response, "results", []) or []:
            idx = int(getattr(item, "index", -1))
            if idx < 0 or idx >= len(pointers):
                continue
            score = float(getattr(item, "relevance_score", 0.0))
            scored.append((pointers[idx], score))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored

    @staticmethod
    def _cosine_similarity(a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a))
        nb = math.sqrt(sum(y * y for y in b))
        if na == 0 or nb == 0:
            return 0.0
        return dot / (na * nb)

    def suggest_topics(self, analysis: CorpusAnalysis, top_k: int = 8) -> list[TopicPointer]:
        max_k = min(top_k, 8)
        if not analysis.source_citations:
            return []

        context = "\n".join(
            f"[{c.citation_id}] {c.excerpt} (source_image={c.source_image}, section={c.section_index})"
            for c in analysis.source_citations
        )
        covered = ", ".join(analysis.covered_themes) or "none"
        gaps = ", ".join(analysis.content_gaps) or "none"

        system_prompt = (
            "You generate grounded topic pointers. Return ONLY valid JSON with "
            "`topic_pointers` as a list of {topic, rationale, relevance_score, citation_ids}. "
            "Use citation_ids from the provided corpus evidence."
        )
        user_prompt = (
            f"Covered themes: {covered}\n"
            f"Content gaps: {gaps}\n\n"
            f"Corpus citations:\n{context}\n\n"
            "Generate ranked topic pointers that are grounded in citations."
        )
        payload = self._call_anthropic_json(system_prompt, user_prompt)
        try:
            draft = _TopicPayload.model_validate(payload)
        except ValidationError as exc:
            raise ValueError(f"Invalid topic pointer payload: {exc}") from exc

        citation_by_id = {c.citation_id: c for c in analysis.source_citations}
        ranked = sorted(
            draft.topic_pointers,
            key=lambda item: item.relevance_score,
            reverse=True,
        )

        generated: list[TopicPointer] = []
        for pointer in ranked:
            citations = [
                citation_by_id[c_id]
                for c_id in pointer.citation_ids
                if c_id in citation_by_id
            ]
            if not citations:
                continue

            generated.append(
                TopicPointer(
                    topic=pointer.topic,
                    rationale=pointer.rationale,
                    relevance_score=max(0.0, min(pointer.relevance_score, 1.0)),
                    citations=citations,
                )
            )

        rerank_query = "most valuable LinkedIn topic not yet covered"
        reranked = self._rerank_pointers(generated, query=rerank_query)

        unique: list[TopicPointer] = []
        unique_embeddings: list[list[float]] = []
        for pointer, rerank_score in reranked:
            candidate_embedding = self._embed_text(f"{pointer.topic}\n{pointer.rationale}")
            is_duplicate = any(
                self._cosine_similarity(candidate_embedding, existing) > 0.85
                for existing in unique_embeddings
            )
            if is_duplicate:
                continue

            unique.append(
                TopicPointer(
                    topic=pointer.topic,
                    rationale=pointer.rationale,
                    relevance_score=max(0.0, min(rerank_score, 1.0)),
                    citations=pointer.citations,
                )
            )
            unique_embeddings.append(candidate_embedding)

            if len(unique) >= max_k:
                break

        return unique
