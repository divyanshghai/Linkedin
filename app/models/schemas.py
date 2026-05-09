"""Pydantic v2 schemas shared by the API, services, and Streamlit client."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


LayoutType = Literal["single-column", "multi-column", "grid", "timeline"]
ToneType = Literal["professional", "casual", "inspirational"]
DensityType = Literal["compact", "balanced", "airy"]


class UploadedImage(BaseModel):
    image_id: str
    filename: str
    content_hash: str
    path: str
    width: int
    height: int
    format: str


class IngestResponse(BaseModel):
    session_id: str
    saved_images: list[UploadedImage] = Field(default_factory=list)
    saved_file_paths: list[str] = Field(default_factory=list)
    duplicates_skipped: list[str] = Field(default_factory=list)


class InfographicSection(BaseModel):
    heading: str = Field(..., min_length=1)
    bullets: list[str] = Field(default_factory=list)
    callouts: list[str] = Field(default_factory=list)


class StyleFingerprint(BaseModel):
    typography_style: str = "bold sans-serif"
    density: DensityType = "balanced"
    content_tone: ToneType = "professional"
    layout_rhythm: str = "stacked sections with clear dividers"
    section_structure: str = "hook, body sections, takeaway"
    carousel_style: str = "LinkedIn educational carousel"
    palette: list[str] = Field(default_factory=lambda: ["#0f172a", "#14b8a6", "#f8fafc"])


class ExtractionResult(BaseModel):
    image_id: str
    source_path: str
    title: str
    sections: list[InfographicSection] = Field(default_factory=list)
    bullets: list[str] = Field(default_factory=list)
    layout_type: LayoutType = "single-column"
    visual_hierarchy: list[str] = Field(default_factory=list)
    section_count: int = 0
    style_fingerprint: StyleFingerprint = Field(default_factory=StyleFingerprint)
    ocr_text: str = ""
    confidence: float = Field(default=0.65, ge=0.0, le=1.0)
    warnings: list[str] = Field(default_factory=list)


class CorpusAnalysis(BaseModel):
    session_id: str
    covered_themes: list[str] = Field(default_factory=list)
    dominant_topics: list[str] = Field(default_factory=list)
    style_fingerprint: StyleFingerprint = Field(default_factory=StyleFingerprint)
    extractions: list[ExtractionResult] = Field(default_factory=list)


class TopicOpportunity(BaseModel):
    id: str
    title: str
    description: str
    relevance_score: float = Field(..., ge=0.0, le=1.0)
    novelty_score: float = Field(..., ge=0.0, le=1.0)
    compatible_style_note: str
    source_evidence: list[str] = Field(default_factory=list)
    approved: bool = True


class GeneratedSection(BaseModel):
    id: str
    eyebrow: str
    heading: str
    body: str
    bullets: list[str] = Field(default_factory=list)
    visual_cue: str = "insight card"


class GeneratedInfographic(BaseModel):
    session_id: str
    title: str
    subtitle: str
    hook: str
    sections: list[GeneratedSection] = Field(default_factory=list)
    cta: str
    layout_type: LayoutType = "single-column"
    style_fingerprint: StyleFingerprint = Field(default_factory=StyleFingerprint)
    version: int = 1


class AnalyzeResponse(BaseModel):
    session_id: str
    analysis: CorpusAnalysis
    opportunities: list[TopicOpportunity]


class GenerateRequest(BaseModel):
    opportunity_ids: list[str] = Field(default_factory=list)
    user_direction: str = ""


class FeedbackRequest(BaseModel):
    action: Literal["add", "remove", "rewrite", "regenerate"]
    section_id: str | None = None
    text: str = ""


class SessionSnapshot(BaseModel):
    session_id: str
    round_number: int = 0
    max_rounds: int = 10
    analysis: CorpusAnalysis | None = None
    opportunities: list[TopicOpportunity] = Field(default_factory=list)
    generated: GeneratedInfographic | None = None
    rendered_png: str | None = None
    rendered_gif: str | None = None
