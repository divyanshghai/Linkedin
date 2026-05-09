"""Jinja2 + Tailwind HTML rendering with Puppeteer and Pillow fallback."""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape
from PIL import Image, ImageDraw, ImageFont

from app.models.schemas import GeneratedInfographic
from app.services.config import get_settings

LOGGER = logging.getLogger(__name__)


class RenderingService:
    def __init__(self) -> None:
        self.root = Path(__file__).resolve().parents[2]
        self.template_dir = self.root / "app" / "rendering"

    def _colors(self, content: GeneratedInfographic) -> tuple[str, str, str]:
        palette = content.style_fingerprint.palette or ["#0f172a", "#14b8a6", "#f8fafc"]
        bg = palette[0]
        accent = palette[1] if len(palette) > 1 else "#14b8a6"
        text = palette[2] if len(palette) > 2 else "#f8fafc"
        if bg.lower() == text.lower():
            text = "#f8fafc"
        return bg, accent, text

    def render_html(self, content: GeneratedInfographic, output_dir: Path) -> Path:
        bg, accent, text = self._colors(content)
        env = Environment(
            loader=FileSystemLoader(str(self.template_dir)),
            autoescape=select_autoescape(["html"]),
        )
        template = env.get_template("infographic.html")
        html = template.render(content=content, bg=bg, accent=accent, text=text)
        output_dir.mkdir(parents=True, exist_ok=True)
        html_path = output_dir / "infographic.html"
        html_path.write_text(html, encoding="utf-8")
        return html_path

    def render_png(self, content: GeneratedInfographic) -> str:
        output_dir = get_settings().storage_path / content.session_id / "outputs"
        output_dir.mkdir(parents=True, exist_ok=True)
        html_path = self.render_html(content, output_dir)
        png_path = output_dir / f"infographic_v{content.version}.png"
        script = self.template_dir / "puppeteer_render.js"

        try:
            subprocess.run(
                ["node", str(script), str(html_path), str(png_path)],
                check=True,
                capture_output=True,
                text=True,
                timeout=30,
                cwd=str(self.root),
            )
            return str(png_path)
        except Exception as exc:
            LOGGER.warning("Puppeteer rendering unavailable, using Pillow fallback: %s", exc)
            self._pillow_render(content, png_path)
            return str(png_path)

    def _pillow_render(self, content: GeneratedInfographic, output: Path) -> None:
        bg, accent, text = self._colors(content)
        image = Image.new("RGB", (1080, 1350), bg)
        draw = ImageDraw.Draw(image)
        font_path = "C:/Windows/Fonts/arial.ttf"
        title_font = ImageFont.truetype(font_path, 54) if Path(font_path).exists() else ImageFont.load_default()
        body_font = ImageFont.truetype(font_path, 26) if Path(font_path).exists() else ImageFont.load_default()
        y = 70
        draw.text((72, y), content.title[:38], fill=text, font=title_font)
        y += 85
        draw.text((72, y), content.subtitle[:70], fill=accent, font=body_font)
        y += 70
        for section in content.sections[:6]:
            draw.rounded_rectangle((72, y, 1008, y + 150), radius=8, outline=accent, width=2)
            draw.text((100, y + 22), section.heading[:42], fill=text, font=body_font)
            draw.text((100, y + 66), section.body[:95], fill=text, font=body_font)
            y += 172
        draw.text((72, 1260), content.cta[:85], fill=accent, font=body_font)
        image.save(output)

    def render_gif(self, content: GeneratedInfographic) -> str:
        output_dir = get_settings().storage_path / content.session_id / "outputs"
        png_path = Path(self.render_png(content))
        gif_path = output_dir / f"carousel_v{content.version}.gif"
        try:
            import imageio.v2 as imageio

            image = imageio.imread(png_path)
            frames = [image for _ in range(4)]
            imageio.mimsave(gif_path, frames, duration=0.9)
        except Exception:
            with Image.open(png_path) as image:
                image.save(
                    gif_path,
                    save_all=True,
                    append_images=[image.copy() for _ in range(3)],
                    duration=900,
                    loop=0,
                )
        return str(gif_path)
