from typing import Literal

from pydantic import BaseModel, Field


class InfographicSection(BaseModel):
    heading: str = Field(..., min_length=1)
    bullets: list[str] = Field(..., min_length=1)


class StyleFingerprint(BaseModel):
    font_style: str = Field(..., min_length=1)
    color_palette_feel: str = Field(..., min_length=1)
    spacing_density: str = Field(..., min_length=1)


class InfographicData(BaseModel):
    title: str = Field(..., min_length=1)
    sections: list[InfographicSection] = Field(..., min_length=1)
    layout_type: Literal["single-column", "multi-column", "grid", "timeline"]
    tone: Literal["professional", "casual", "inspirational"]
    visual_hierarchy: list[str] = Field(..., min_length=1)
    style_fingerprint: StyleFingerprint
