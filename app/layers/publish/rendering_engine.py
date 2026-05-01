from __future__ import annotations

import tempfile
import textwrap
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, TemplateNotFound, select_autoescape
from PIL import Image, ImageDraw, ImageFont

CANVAS_WIDTH = 1080
CANVAS_HEIGHT = 1350


class TemplateSelector:
    """Map layout styles to concrete Jinja template files."""

    _TEMPLATE_MAP = {
        "single-column": "single_column.html",
        "multi-column": "multi_column.html",
        "grid": "grid.html",
        "timeline": "timeline.html",
    }

    def __init__(self, templates_dir: Path) -> None:
        self._templates_dir = templates_dir

    def select(self, style_fingerprint: dict[str, Any]) -> str:
        layout_type = str(style_fingerprint.get("layout_type", "single-column")).strip()
        template_name = self._TEMPLATE_MAP.get(layout_type, "single_column.html")
        template_path = self._templates_dir / template_name
        if not template_path.exists():
            raise FileNotFoundError(f"Missing template for layout '{layout_type}': {template_path}")
        return template_name


class HTMLRenderer:
    """Render infographic payload into a styled HTML document string."""

    def __init__(self, templates_dir: Path) -> None:
        self._env = Environment(
            loader=FileSystemLoader(str(templates_dir)),
            autoescape=select_autoescape(["html", "xml"]),
            trim_blocks=True,
            lstrip_blocks=True,
        )

    def render(self, template_name: str, infographic_content: dict[str, Any]) -> str:
        try:
            template = self._env.get_template(template_name)
        except TemplateNotFound as exc:
            raise FileNotFoundError(f"Template not found: {template_name}") from exc

        return template.render(
            content=infographic_content,
            tailwind_cdn="https://cdn.tailwindcss.com",
        )


class RenderingEngine:
    """
    Render infographic JSON into HTML, then draw a 1080x1350 PNG with Pillow.

    This intentionally skips browser screenshotting (Puppeteer) and uses
    ImageDraw primitives with system/default fonts.
    """

    def __init__(
        self,
        templates_dir: str | Path = "templates",
        output_dir: str | Path | None = None,
    ) -> None:
        self._templates_dir = Path(templates_dir)
        self._selector = TemplateSelector(self._templates_dir)
        self._html_renderer = HTMLRenderer(self._templates_dir)
        self._output_dir = Path(output_dir) if output_dir else Path(tempfile.gettempdir())
        self._output_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
        for candidate in ("arial.ttf", "segoeui.ttf", "calibri.ttf"):
            try:
                return ImageFont.truetype(candidate, size=size)
            except OSError:
                continue
        return ImageFont.load_default()

    @staticmethod
    def _extract_bullets(section: dict[str, Any]) -> list[str]:
        body = str(section.get("body", "")).strip()
        if not body:
            return []
        lines = [line.strip(" -\t") for line in body.splitlines() if line.strip()]
        if len(lines) > 1:
            return lines
        sentence_split = [seg.strip() for seg in body.split(". ") if seg.strip()]
        return sentence_split if sentence_split else [body]

    def _draw_to_image(self, infographic_content: dict[str, Any]) -> Image.Image:
        image = Image.new("RGB", (CANVAS_WIDTH, CANVAS_HEIGHT), color="#F8FAFC")
        draw = ImageDraw.Draw(image)

        title_font = self._load_font(56)
        subtitle_font = self._load_font(32)
        heading_font = self._load_font(34)
        bullet_font = self._load_font(24)

        title = str(infographic_content.get("title", "Untitled Infographic"))
        subtitle = str(infographic_content.get("subtitle", "")).strip()
        sections = infographic_content.get("sections", []) or []

        draw.rectangle([(40, 40), (CANVAS_WIDTH - 40, 220)], fill="#E2E8F0")
        draw.text((70, 70), title, font=title_font, fill="#0F172A")
        if subtitle:
            draw.text((70, 150), subtitle, font=subtitle_font, fill="#334155")

        y = 260
        for section in sections:
            heading = str(section.get("heading", "")).strip() or "Section"
            draw.text((70, y), heading, font=heading_font, fill="#111827")
            y += 48

            for bullet in self._extract_bullets(section):
                wrapped = textwrap.wrap(bullet, width=72) or [bullet]
                for line in wrapped:
                    draw.text((95, y), f"- {line}", font=bullet_font, fill="#1F2937")
                    y += 34
                y += 8

            y += 24
            if y > CANVAS_HEIGHT - 120:
                break

        return image

    def render_infographic(
        self,
        session_id: str,
        infographic_content: dict[str, Any],
        style_fingerprint: dict[str, Any],
    ) -> str:
        template_name = self._selector.select(style_fingerprint=style_fingerprint)
        _html = self._html_renderer.render(
            template_name=template_name,
            infographic_content=infographic_content,
        )
        image = self._draw_to_image(infographic_content=infographic_content)

        output_path = self._output_dir / f"{session_id}_infographic.png"
        image.save(output_path, format="PNG")
        return str(output_path)
