"""Layer 5: Embedding & Vector Store."""

from __future__ import annotations

from collections import defaultdict

import chromadb
import cohere
from anthropic import Anthropic
from rank_bm25 import BM25Okapi

from app.utils.settings import get_settings

ANTHROPIC_MODEL = "claude-3-5-sonnet-20241022"


def _tokenize(text: str) -> list[str]:
    return [token for token in text.lower().split() if token]


def _cohere_embeddings_to_float_lists(response: object) -> list[list[float]]:
    embeddings = getattr(response, "embeddings", None)
    if embeddings is None:
        raise RuntimeError("Cohere embed response missing embeddings.")

    if hasattr(embeddings, "float") and embeddings.float is not None:
        return embeddings.float
    if isinstance(embeddings, list):
        return embeddings
    raise RuntimeError("Unexpected Cohere embedding response format.")


class EmbeddingStore:
    def __init__(self, session_id: str):
        settings = get_settings()
        if not settings.cohere_api_key:
            raise ValueError("Missing Cohere API key. Set `COHERE_API_KEY` in environment.")

        self.session_id = session_id
        self.client = chromadb.PersistentClient(path="/tmp/chroma")
        self.collection = self.client.get_or_create_collection(f"session_{session_id}")
        self.all_texts: list[str] = []
        self._all_metadatas: list[dict] = []
        self._all_ids: list[str] = []
        self._id_counter = 0
        self._cohere = cohere.Client(api_key=settings.cohere_api_key)

    def embed_and_store(self, nodes: list):
        if not nodes:
            return

        texts = [getattr(node, "text", "") for node in nodes]
        metadatas = [getattr(node, "metadata", {}) or {} for node in nodes]

        response = self._cohere.embed(
            texts=texts,
            model="embed-english-v3.0",
            input_type="search_document",
        )
        embeddings = _cohere_embeddings_to_float_lists(response)

        ids = []
        for _ in texts:
            ids.append(f"{self.session_id}_{self._id_counter}")
            self._id_counter += 1

        self.collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )

        self.all_texts.extend(texts)
        self._all_metadatas.extend(metadatas)
        self._all_ids.extend(ids)

    def hybrid_search(self, query: str, top_k=5) -> list:
        if top_k <= 0:
            return []

        dense_response = self._cohere.embed(
            texts=[query],
            model="embed-english-v3.0",
            input_type="search_query",
        )
        query_embedding = _cohere_embeddings_to_float_lists(dense_response)[0]
        dense = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas"],
        )

        dense_ids = (dense.get("ids") or [[]])[0]
        dense_docs = (dense.get("documents") or [[]])[0]
        dense_metas = (dense.get("metadatas") or [[]])[0]
        dense_lookup = {
            doc_id: {"text": text, "metadata": metadata or {}}
            for doc_id, text, metadata in zip(dense_ids, dense_docs, dense_metas)
        }

        bm25_ids: list[str] = []
        if self.all_texts:
            tokenized_corpus = [_tokenize(text) for text in self.all_texts]
            bm25 = BM25Okapi(tokenized_corpus)
            scores = bm25.get_scores(_tokenize(query))
            ranked_indices = sorted(
                range(len(scores)),
                key=lambda idx: scores[idx],
                reverse=True,
            )[:top_k]
            bm25_ids = [self._all_ids[idx] for idx in ranked_indices]

        rrf_k = 60
        fused_scores: dict[str, float] = defaultdict(float)
        for rank, doc_id in enumerate(dense_ids, start=1):
            fused_scores[doc_id] += 1.0 / (rrf_k + rank)
        for rank, doc_id in enumerate(bm25_ids, start=1):
            fused_scores[doc_id] += 1.0 / (rrf_k + rank)

        merged_ids = [
            doc_id
            for doc_id, _ in sorted(
                fused_scores.items(),
                key=lambda item: item[1],
                reverse=True,
            )[:top_k]
        ]

        results: list[dict] = []
        for doc_id in merged_ids:
            if doc_id in dense_lookup:
                results.append(dense_lookup[doc_id])
                continue
            if doc_id in self._all_ids:
                idx = self._all_ids.index(doc_id)
                results.append(
                    {
                        "text": self.all_texts[idx],
                        "metadata": self._all_metadatas[idx],
                    }
                )
        return results

    def delete_collection(self):
        self.client.delete_collection(f"session_{self.session_id}")


def hyde_rewrite(query: str) -> str:
    settings = get_settings()
    if not settings.anthropic_api_key:
        raise ValueError("Missing Anthropic API key. Set `ANTHROPIC_API_KEY` in environment.")

    client = Anthropic(api_key=settings.anthropic_api_key)
    response = client.messages.create(
        model=ANTHROPIC_MODEL,
        max_tokens=220,
        messages=[
            {
                "role": "user",
                "content": (
                    "Write one paragraph that would appear in a LinkedIn infographic about: "
                    f"{query}. Return only the paragraph."
                ),
            }
        ],
    )
    paragraph = "".join(
        block.text for block in response.content if getattr(block, "type", None) == "text"
    ).strip()
    if not paragraph:
        raise RuntimeError("Claude returned empty rewrite response.")
    return paragraph
