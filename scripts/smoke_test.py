from io import BytesIO
from pathlib import Path
import sys

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import main


def make_image(index: int) -> bytes:
    image = Image.new("RGB", (1080, 1350), (15 + index * 25, 23 + index * 20, 42 + index * 15))
    draw = ImageDraw.Draw(image)
    draw.text((80, 80), f"AI Workflow {index + 1}", fill=(248, 250, 252))
    draw.text((80, 160), "Capture signals\nFind gaps\nImprove carousel", fill=(20, 184, 166))
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


client = TestClient(main.app)
session_id = client.post("/session/start").json()["session_id"]
files = [
    ("files", (f"sample-{index}.png", make_image(index), "image/png"))
    for index in range(3)
]

ingest = client.post(f"/ingest?session_id={session_id}", files=files)
print("ingest", ingest.status_code, len(ingest.json().get("saved_images", [])), flush=True)

analysis = client.post(f"/analyze?session_id={session_id}")
print("analyze", analysis.status_code, analysis.text[:400], flush=True)
analysis.raise_for_status()

opportunity_ids = [item["id"] for item in analysis.json()["opportunities"][:5]]
generated = client.post(
    f"/generate/{session_id}",
    json={"opportunity_ids": opportunity_ids, "user_direction": "make it crisp"},
)
print("generate", generated.status_code, generated.text[:400], flush=True)
generated.raise_for_status()

rendered = client.post(f"/render/{session_id}")
print("render", rendered.status_code, rendered.text[:400], flush=True)
rendered.raise_for_status()
