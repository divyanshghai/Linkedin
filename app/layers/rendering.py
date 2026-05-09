"""Layer 9: Rendering."""

from __future__ import annotations

from pathlib import Path

from jinja2 import Environment, FileSystemLoader
from PIL import Image, ImageColor, ImageDraw, ImageFont

from app.layers.generation import InfographicContent


def wrap_text(draw, text, font, max_width: int) -> list[str]:
    words = text.split()
    if not words:
        return []

    lines: list[str] = []
    current = words[0]
    for word in words[1:]:
        candidate = f"{current} {word}"
        if draw.textlength(candidate, font=font) <= max_width:
            current = candidate
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


class RenderingEngine:
    def __init__(self, project_root: str | None = None) -> None:
        self.project_root = Path(project_root or ".").resolve()

    def select_template(self, layout_type: str) -> str:
        _ = layout_type  # Reserved for future branching.
        return "templates/single_column.html"

    def render_html(self, content: InfographicContent) -> str:
        template_file = self.select_template(content.layout_type)
        template_path = self.project_root / template_file
        env = Environment(
            loader=FileSystemLoader(str(template_path.parent)),
            autoescape=True,
        )
        template = env.get_template(template_path.name)
        return template.render(
            title=content.title,
            subtitle=content.subtitle,
            sections=[section.model_dump() for section in content.sections],
            cta=content.cta,
            color_theme=content.color_theme,
        )

    def render_png(self, content: InfographicContent, output_path: str) -> str:
        background = content.color_theme.strip() if content.color_theme else "#0A0E1A"
        try:
            ImageColor.getrgb(background)
        except ValueError:
            background = "#0A0E1A"

        image = Image.new("RGB", (1080, 1350), color=background)
        draw = ImageDraw.Draw(image)
        title_font = ImageFont.load_default()
        subtitle_font = ImageFont.load_default()
        heading_font = ImageFont.load_default()
        body_font = ImageFont.load_default()
        cta_font = ImageFont.load_default()

        text_color = "#F8FAFC"
        accent_color = "#38BDF8"

        y = 60

        title_width = draw.textlength(content.title, font=title_font)
        title_x = max(int((1080 - title_width) / 2), 20)
        draw.text((title_x, y), content.title, fill=text_color, font=title_font)
        y += 34

        draw.line([(80, y), (1000, y)], fill=accent_color, width=2)
        y += 20

        subtitle_width = draw.textlength(content.subtitle, font=subtitle_font)
        subtitle_x = max(int((1080 - subtitle_width) / 2), 20)
        draw.text((subtitle_x, y), content.subtitle, fill=text_color, font=subtitle_font)
        y += 48

        for section in content.sections:
            # Faux bold by drawing heading twice with 1px offset.
            draw.text((90, y), section.heading, fill=text_color, font=heading_font)
            draw.text((91, y), section.heading, fill=text_color, font=heading_font)
            y += 28

            lines = wrap_text(draw, section.body, body_font, max_width=900)
            for line in lines:
                draw.text((90, y), line, fill=text_color, font=body_font)
                y += 22

            y += 16
            if y > 1210:
                break

        cta_width = draw.textlength(content.cta, font=cta_font)
        cta_x = max(int((1080 - cta_width) / 2), 20)
        draw.text((cta_x, 1290), content.cta, fill=accent_color, font=cta_font)

        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        image.save(out_path, format="PNG")
        return str(out_path)
