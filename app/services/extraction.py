"""OCR plus vision-style structured extraction with deterministic fallbacks."""

from __future__ import annotations

import json
import logging
import re
from collections import Counter
from pathlib import Path
from uuid import uuid4

from PIL import Image, ImageStat
from pydantic import ValidationError

from app.models.schemas import (
    CorpusAnalysis,
    ExtractionResult,
    InfographicSection,
    StyleFingerprint,
    UploadedImage,
)
from app.services.config import get_settings
from app.services.llm import refine_image_schema_with_llm

LOGGER = logging.getLogger(__name__)


def _ocr_text(path: str) -> tuple[str, list[str]]:
    warnings: list[str] = []
    try:
        import pytesseract

        text = pytesseract.image_to_string(Image.open(path)).strip()
        if text:
            return text, warnings
        warnings.append("OCR returned no text; using visual heuristics.")
    except Exception as exc:
        warnings.append(f"OCR fallback used because Tesseract/PaddleOCR is unavailable: {exc}")
    return "", warnings


def _clean_lines(text: str) -> list[str]:
    lines = [re.sub(r"\s+", " ", line).strip(" -*•\t") for line in text.splitlines()]
    return [line for line in lines if len(line) >= 3]


def _dominant_palette(path: str) -> list[str]:
    with Image.open(path).convert("RGB") as image:
        image.thumbnail((96, 96))
        colors = image.getcolors(maxcolors=96 * 96) or []
    ranked = sorted(colors, key=lambda item: item[0], reverse=True)[:6]
    palette = []
    for _, rgb in ranked:
        if rgb not in [(255, 255, 255), (0, 0, 0)]:
            palette.append("#%02x%02x%02x" % rgb)
    return palette[:3] or ["#0f172a", "#14b8a6", "#f8fafc"]


def _visual_density(path: str) -> str:
    with Image.open(path).convert("L") as image:
        stat = ImageStat.Stat(image)
        stddev = stat.stddev[0]
    if stddev > 72:
        return "compact"
    if stddev < 40:
        return "airy"
    return "balanced"


def _infer_layout(width: int, height: int, section_count: int) -> str:
    if section_count >= 6:
        return "grid"
    if height > width * 1.15:
        return "single-column"
    if section_count >= 4:
        return "multi-column"
    return "timeline"


def _sections_from_lines(lines: list[str]) -> list[InfographicSection]:
    if not lines:
        return [
            InfographicSection(
                heading="Core Insight",
                bullets=[
                    "The source image is visually driven, so the pipeline inferred structure from layout.",
                    "Use the editable draft to add domain-specific facts before final export.",
                ],
            )
        ]

    content_lines = lines[1:] if len(lines) > 1 else lines
    sections: list[InfographicSection] = []
    current_heading = content_lines[0] if content_lines else "Key Points"
    current_bullets: list[str] = []

    for line in content_lines[1:]:
        looks_like_heading = len(line.split()) <= 6 and not line.endswith(".")
        if looks_like_heading and current_bullets:
            sections.append(InfographicSection(heading=current_heading, bullets=current_bullets[:4]))
            current_heading = line
            current_bullets = []
        else:
            current_bullets.append(line)

    if current_heading or current_bullets:
        sections.append(
            InfographicSection(
                heading=current_heading or "Key Points",
                bullets=current_bullets[:4] or content_lines[:3],
            )
        )
    return sections[:6]


def _extract_one(upload: UploadedImage) -> ExtractionResult:
    text, warnings = _ocr_text(upload.path)
    lines = _clean_lines(text)
    title = lines[0] if lines else Path(upload.filename).stem.replace("_", " ").title()
    sections = _sections_from_lines(lines)
    layout = _infer_layout(upload.width, upload.height, len(sections))
    density = _visual_density(upload.path)
    palette = _dominant_palette(upload.path)

    all_bullets = [bullet for section in sections for bullet in section.bullets]
    style = StyleFingerprint(
        typography_style="bold editorial sans-serif" if len(title) < 50 else "dense educational sans-serif",
        density=density,
        content_tone="professional",
        layout_rhythm="numbered vertical rhythm" if layout == "timeline" else "modular section rhythm",
        section_structure=f"{len(sections)} sections with concise bullets",
        carousel_style="LinkedIn carousel/post infographic",
        palette=palette,
    )
    result = ExtractionResult(
        image_id=upload.image_id,
        source_path=upload.path,
        title=title,
        sections=sections,
        bullets=all_bullets,
        layout_type=layout,
        visual_hierarchy=["large hook/title", "section headings", "short supporting bullets", "CTA/footer"],
        section_count=len(sections),
        style_fingerprint=style,
        ocr_text=text,
        confidence=0.82 if text else 0.55,
        warnings=warnings,
    )
    settings = get_settings()
    if settings.anthropic_api_key or settings.openai_api_key:
        return refine_image_schema_with_llm(
            image_path=upload.path,
            draft=result,
            schema_type=ExtractionResult,
            prompt=(
                "You are an infographic extraction engine. Combine OCR and visual reasoning. "
                "Return only JSON that validates against the provided draft schema. Preserve source-visible facts."
            ),
        )
    return result


def analyze_images(session_id: str, uploads: list[UploadedImage]) -> CorpusAnalysis:
    extractions: list[ExtractionResult] = []
    for upload in uploads:
        try:
            extractions.append(_extract_one(upload))
        except (OSError, ValidationError, ValueError) as exc:
            LOGGER.exception("Extraction failed for %s", upload.path)
            extractions.append(
                ExtractionResult(
                    image_id=upload.image_id or uuid4().hex[:8],
                    source_path=upload.path,
                    title=Path(upload.filename).stem.title(),
                    warnings=[f"Extraction failed gracefully: {exc}"],
                )
            )

    text = " ".join(
        [item.title for item in extractions]
        + [section.heading for item in extractions for section in item.sections]
        + [bullet for item in extractions for bullet in item.bullets]
    )
    words = [
        word.lower()
        for word in re.findall(r"[A-Za-z][A-Za-z\-]{3,}", text)
        if word.lower()
        not in {"with", "that", "this", "from", "your", "into", "about", "will", "more", "what"}
    ]
    dominant = [word for word, _ in Counter(words).most_common(10)]

    density = Counter(item.style_fingerprint.density for item in extractions).most_common(1)
    palette = []
    for item in extractions:
        palette.extend(item.style_fingerprint.palette)
    style = StyleFingerprint(
        density=density[0][0] if density else "balanced",
        content_tone="professional",
        typography_style="bold sans-serif, high-contrast hierarchy",
        layout_rhythm="carousel-ready vertical modules",
        section_structure="hook, evidence, action takeaway",
        carousel_style="modern LinkedIn educational carousel",
        palette=list(dict.fromkeys(palette))[:4] or ["#0f172a", "#14b8a6", "#f8fafc"],
    )

    return CorpusAnalysis(
        session_id=session_id,
        covered_themes=dominant[:8],
        dominant_topics=dominant[:6],
        style_fingerprint=style,
        extractions=extractions,
    )


def cached_analysis_path(session_id: str, base_dir: Path) -> Path:
    return base_dir / session_id / "analysis.json"
