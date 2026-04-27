from pydantic import BaseModel, Field


class SourceCitation(BaseModel):
    citation_id: str = Field(..., description="Stable identifier for a retrieved source.")
    source_image: str = Field(..., description="Source image path or id.")
    section_index: int = Field(..., ge=0, description="Section index in source image.")
    excerpt: str = Field(..., min_length=1, description="Short supporting quote/snippet.")


class CorpusAnalysis(BaseModel):
    session_id: str
    covered_themes: list[str] = Field(default_factory=list)
    content_gaps: list[str] = Field(default_factory=list)
    source_citations: list[SourceCitation] = Field(default_factory=list)


class TopicPointer(BaseModel):
    topic: str = Field(..., min_length=1)
    rationale: str = Field(..., min_length=1)
    relevance_score: float = Field(..., ge=0.0, le=1.0)
    citations: list[SourceCitation] = Field(default_factory=list)


class GroundingIssue(BaseModel):
    claim: str = Field(..., min_length=1)
    reason: str = Field(..., min_length=1)


class GroundedPointerResult(BaseModel):
    pointer: TopicPointer
    hallucinated_claims: list[GroundingIssue] = Field(default_factory=list)
