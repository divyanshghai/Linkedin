"""Topic gap detection and opportunity ranking."""

from __future__ import annotations

import re
from uuid import uuid4

from app.models.schemas import CorpusAnalysis, TopicOpportunity
from app.retrieval.store import EmbeddingIndex, cosine

BASE_OPPORTUNITIES = [
    ("Common mistakes", "Show the traps readers should avoid before applying the advice."),
    ("Before and after", "Contrast the old way with the improved workflow in a visual sequence."),
    ("Decision checklist", "Turn the topic into a practical save-worthy checklist."),
    ("Metrics that matter", "Add measurable signals so the advice feels grounded and concrete."),
    ("Myth versus reality", "Debunk a misconception already implied by the source material."),
    ("Implementation roadmap", "Break the idea into first, next, and final actions."),
    ("Red flags", "Help readers identify when the strategy is failing or misapplied."),
    ("Quick audit", "Create a self-assessment that maps well to a carousel slide."),
    ("Tool stack", "Summarize the lightweight tools or inputs needed to execute the workflow."),
    ("Executive summary", "Compress the idea into a concise leadership-friendly narrative."),
]


def _theme_text(analysis: CorpusAnalysis) -> str:
    chunks = analysis.covered_themes + analysis.dominant_topics
    for extraction in analysis.extractions:
        chunks.append(extraction.title)
        chunks.extend(section.heading for section in extraction.sections)
    return " ".join(chunks)


def suggest_opportunities(analysis: CorpusAnalysis, index: EmbeddingIndex) -> list[TopicOpportunity]:
    covered_text = _theme_text(analysis)
    covered_vector = index._embed([covered_text or "infographic"], "search_document")[0]
    opportunities: list[TopicOpportunity] = []
    topic_hint = ", ".join(analysis.dominant_topics[:3]) or "the uploaded infographic theme"

    for title, description in BASE_OPPORTUNITIES:
        query = f"{title}: {description} for {topic_hint}"
        vector = index._embed([query], "search_query")[0]
        similarity = cosine(vector, covered_vector)
        novelty = max(0.0, min(1.0, 1.0 - similarity))
        hits = index.search(query, top_k=2)
        source_evidence = [f"{hit.text[:150]} ({hit.score:.2f})" for hit in hits]
        relevance = max(0.35, min(0.98, 0.72 + (hits[0].score if hits else 0.0) * 0.2 + novelty * 0.18))
        opportunities.append(
            TopicOpportunity(
                id=uuid4().hex[:10],
                title=f"{title}: {topic_hint.title()}",
                description=re.sub(r"\s+", " ", description),
                relevance_score=relevance,
                novelty_score=novelty,
                compatible_style_note=(
                    f"Use {analysis.style_fingerprint.density} spacing and "
                    f"{analysis.style_fingerprint.section_structure.lower()}."
                ),
                source_evidence=source_evidence,
            )
        )

    deduped: list[TopicOpportunity] = []
    seen_keys: set[str] = set()
    for item in sorted(opportunities, key=lambda row: (row.relevance_score, row.novelty_score), reverse=True):
        key = item.title.split(":")[0].lower()
        if key in seen_keys:
            continue
        seen_keys.add(key)
        deduped.append(item)
    return deduped[:8]
