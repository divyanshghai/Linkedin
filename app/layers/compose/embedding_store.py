import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from uuid import uuid4
import json
from urllib import error, request

import chromadb
import cohere
from llama_index.core.schema import TextNode

from app.utils.settings import get_settings

ANTHROPIC_API_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_MODEL = "claude-3-5-sonnet-20241022"
HYDE_SYSTEM_PROMPT = """
You write concise hypothetical reference passages for semantic retrieval.
Given a user query, produce a plausible document that would directly answer it.
Do not mention that the document is hypothetical. Return plain text only.
""".strip()


def hyde_rewrite(query: str) -> str:
    settings = get_settings()
    if not settings.anthropic_api_key:
        return query

    payload = {
        "model": ANTHROPIC_MODEL,
        "max_tokens": 400,
        "system": HYDE_SYSTEM_PROMPT,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": f"Query: {query}\n\nWrite the best possible answer document.",
                    }
                ],
            }
        ],
    }
    data = json.dumps(payload).encode("utf-8")
    req = request.Request(
        ANTHROPIC_API_URL,
        data=data,
        headers={
            "content-type": "application/json",
            "x-api-key": settings.anthropic_api_key,
            "anthropic-version": "2023-06-01",
        },
        method="POST",
    )

    try:
        with request.urlopen(req, timeout=45) as resp:
            body = resp.read().decode("utf-8")
    except (error.HTTPError, error.URLError):
        return query

    decoded = json.loads(body)
    text_blocks = [
        block.get("text", "").strip()
        for block in decoded.get("content", [])
        if block.get("type") == "text"
    ]
    rewritten = "\n".join(part for part in text_blocks if part).strip()
    return rewritten or query


class EmbeddingStore:
    def __init__(
        self,
        session_id: str,
        nodes: list[TextNode],
        persist_root: str = "/tmp/chroma_sessions",
    ) -> None:
        settings = get_settings()
        if not settings.cohere_api_key:
            raise ValueError("Missing Cohere API key. Set `COHERE_API_KEY` in environment.")

        self.session_id = session_id
        self.nodes = nodes
        self.persist_root = Path(persist_root)
        self.persist_root.mkdir(parents=True, exist_ok=True)
        self.session_path = self.persist_root / session_id
        self.session_path.mkdir(parents=True, exist_ok=True)

        self._cohere = cohere.Client(api_key=settings.cohere_api_key)
        self._client = chromadb.PersistentClient(path=str(self.session_path))
        self._collection = self._client.get_or_create_collection(name=session_id)

        self._store_nodes(nodes)

    def _embed_texts(self, texts: list[str], input_type: str) -> list[list[float]]:
        response = self._cohere.embed(
            texts=texts,
            model="embed-v3.0",
            input_type=input_type,
            embedding_types=["float"],
        )

        embeddings = getattr(response, "embeddings", None)
        if embeddings is None:
            raise RuntimeError("Cohere embed response missing embeddings.")

        if hasattr(embeddings, "float"):
            return embeddings.float
        if isinstance(embeddings, list):
            return embeddings
        raise RuntimeError("Unexpected Cohere embedding response format.")

    def _store_nodes(self, nodes: list[TextNode]) -> None:
        if not nodes:
            return

        texts = [node.text for node in nodes]
        embeddings = self._embed_texts(texts=texts, input_type="search_document")
        metadatas = [node.metadata or {} for node in nodes]
        ids = [f"{self.session_id}-{idx}-{uuid4().hex}" for idx in range(len(nodes))]

        self._collection.add(
            ids=ids,
            documents=texts,
            metadatas=metadatas,
            embeddings=embeddings,
        )

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"\b\w+\b", text.lower())

    def _bm25_rank(self, query: str, top_k: int) -> list[str]:
        records = self._collection.get(include=["documents"])
        ids = records.get("ids", []) or []
        documents = records.get("documents", []) or []
        if not ids or not documents:
            return []

        tokenized_docs = [self._tokenize(doc) for doc in documents]
        query_terms = self._tokenize(query)
        if not query_terms:
            return []

        n_docs = len(tokenized_docs)
        avgdl = sum(len(doc) for doc in tokenized_docs) / max(n_docs, 1)
        k1 = 1.5
        b = 0.75

        doc_freq: dict[str, int] = defaultdict(int)
        for doc in tokenized_docs:
            for term in set(doc):
                doc_freq[term] += 1

        scores: list[tuple[str, float]] = []
        for doc_id, doc_tokens in zip(ids, tokenized_docs):
            frequencies = Counter(doc_tokens)
            doc_len = len(doc_tokens)
            score = 0.0
            for term in query_terms:
                if term not in frequencies:
                    continue
                df = doc_freq.get(term, 0)
                idf = math.log(1 + (n_docs - df + 0.5) / (df + 0.5))
                tf = frequencies[term]
                numerator = tf * (k1 + 1)
                denominator = tf + k1 * (1 - b + b * (doc_len / max(avgdl, 1e-9)))
                score += idf * (numerator / denominator)
            scores.append((doc_id, score))

        scores.sort(key=lambda item: item[1], reverse=True)
        return [doc_id for doc_id, score in scores[:top_k] if score > 0]

    def _dense_rank(self, query: str, top_k: int) -> list[str]:
        hyde_query = hyde_rewrite(query)
        query_embedding = self._embed_texts([hyde_query], input_type="search_query")[0]
        result = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas"],
        )
        ranked_ids = result.get("ids", [[]])
        return ranked_ids[0] if ranked_ids else []

    @staticmethod
    def _rrf_merge(
        dense_ids: list[str], bm25_ids: list[str], top_k: int, rrf_k: int = 60
    ) -> list[str]:
        scores: dict[str, float] = defaultdict(float)
        for rank, doc_id in enumerate(dense_ids, start=1):
            scores[doc_id] += 1.0 / (rrf_k + rank)
        for rank, doc_id in enumerate(bm25_ids, start=1):
            scores[doc_id] += 1.0 / (rrf_k + rank)

        merged = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        return [doc_id for doc_id, _ in merged[:top_k]]

    def hybrid_search(self, query: str, top_k: int = 5) -> list[TextNode]:
        dense_ids = self._dense_rank(query=query, top_k=top_k)
        bm25_ids = self._bm25_rank(query=query, top_k=top_k)
        merged_ids = self._rrf_merge(dense_ids=dense_ids, bm25_ids=bm25_ids, top_k=top_k)

        if not merged_ids:
            return []

        records = self._collection.get(ids=merged_ids, include=["documents", "metadatas"])
        ids = records.get("ids", []) or []
        documents = records.get("documents", []) or []
        metadatas = records.get("metadatas", []) or []
        by_id = {
            doc_id: TextNode(text=text, metadata=metadata or {})
            for doc_id, text, metadata in zip(ids, documents, metadatas)
        }

        return [by_id[doc_id] for doc_id in merged_ids if doc_id in by_id]

    def delete_session(self) -> None:
        self._client.delete_collection(name=self.session_id)

    def __enter__(self) -> "EmbeddingStore":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.delete_session()
