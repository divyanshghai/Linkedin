"""Structured infographic content generation and edit iteration."""

from __future__ import annotations

import re
from uuid import uuid4

from app.models.schemas import (
    CorpusAnalysis,
    FeedbackRequest,
    GeneratedInfographic,
    GeneratedSection,
    TopicOpportunity,
)


def _shorten(text: str, limit: int = 105) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= limit:
        return text
    return text[: limit - 1].rsplit(" ", 1)[0] + "."


def generate_infographic(
    session_id: str,
    analysis: CorpusAnalysis,
    opportunities: list[TopicOpportunity],
    user_direction: str = "",
) -> GeneratedInfographic:
    selected = [item for item in opportunities if item.approved][:6] or opportunities[:6]
    primary_topic = (analysis.dominant_topics[0] if analysis.dominant_topics else "Infographic Strategy").title()
    palette = analysis.style_fingerprint.palette or ["#0f172a", "#14b8a6", "#f8fafc"]

    sections: list[GeneratedSection] = []
    for index, opportunity in enumerate(selected, start=1):
        action = opportunity.description.rstrip(".")
        evidence = opportunity.source_evidence[0].split(" (", 1)[0] if opportunity.source_evidence else ""
        sections.append(
            GeneratedSection(
                id=uuid4().hex[:8],
                eyebrow=f"Opportunity {index}",
                heading=_shorten(opportunity.title.split(":", 1)[0], 48),
                body=_shorten(f"{action}. Anchor it in {primary_topic.lower()} so the addition feels native.", 140),
                bullets=[
                    _shorten(evidence or f"Connect directly to the existing {primary_topic.lower()} narrative.", 90),
                    "Keep the copy concrete, scannable, and visually chunked.",
                ],
                visual_cue=["checklist", "comparison", "metric card", "roadmap", "callout"][index % 5],
            )
        )

    if user_direction.strip():
        sections.insert(
            0,
            GeneratedSection(
                id=uuid4().hex[:8],
                eyebrow="Direction",
                heading="Custom Angle",
                body=_shorten(user_direction, 130),
                bullets=["Fold this angle into the final post without changing the source tone."],
                visual_cue="editor note",
            ),
        )

    return GeneratedInfographic(
        session_id=session_id,
        title=f"{primary_topic}: What To Add Next",
        subtitle="AI-detected gaps turned into a sharper LinkedIn infographic draft",
        hook=f"Your source set already covers {primary_topic.lower()}. The missed opportunity is making it more actionable.",
        sections=sections[:7],
        cta="Save this, adapt the checklist, and turn the strongest gap into your next carousel.",
        layout_type="single-column",
        style_fingerprint=analysis.style_fingerprint.model_copy(update={"palette": palette}),
    )


def apply_feedback(content: GeneratedInfographic, feedback: FeedbackRequest) -> GeneratedInfographic:
    updated = content.model_copy(deep=True)
    updated.version += 1

    if feedback.action == "remove" and feedback.section_id:
        updated.sections = [section for section in updated.sections if section.id != feedback.section_id]
        return updated

    if feedback.action == "add":
        updated.sections.append(
            GeneratedSection(
                id=uuid4().hex[:8],
                eyebrow="Added",
                heading="New Section",
                body=_shorten(feedback.text or "A practical addition for the final infographic.", 140),
                bullets=["Review and refine this section before export."],
                visual_cue="added card",
            )
        )
        return updated

    if feedback.action in {"rewrite", "regenerate"} and feedback.section_id:
        for section in updated.sections:
            if section.id != feedback.section_id:
                continue
            if feedback.action == "rewrite" and feedback.text:
                section.body = _shorten(feedback.text, 150)
                section.bullets = ["Edited by reviewer.", "Kept concise for visual readability."]
            else:
                section.heading = f"Sharper {section.heading}".strip()
                section.body = _shorten(
                    f"Make this more specific: {section.body} Add a crisp action and remove vague phrasing.",
                    150,
                )
            break
    return updated
