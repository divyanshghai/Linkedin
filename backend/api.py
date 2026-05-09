from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from agent import LinkedInAgent
from database import DraftDatabase
from style_extractor import StyleExtractor

app = FastAPI(title="linkedin-agent-backend")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

db = DraftDatabase("backend/drafts.db")
agent = LinkedInAgent(db)
style_extractor = StyleExtractor("backend/style_profile.json")
UPLOAD_DIR = Path("backend/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


class EditDraftPayload(BaseModel):
    text: str = Field(..., min_length=1)


class ConfigPayload(BaseModel):
    freq: int = Field(1, ge=1, le=20)
    topic: str = Field(default="AI automation and growth")
    audience: str = Field(default="builders and founders")


@app.post("/api/images")
async def upload_images(files: list[UploadFile] = File(...)) -> dict[str, Any]:
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded.")

    image_paths: list[Path] = []
    for file in files:
        filename = f"{len(image_paths)+1:02d}_{file.filename}"
        output_path = UPLOAD_DIR / filename
        output_path.write_bytes(await file.read())
        image_paths.append(output_path)

    profile = style_extractor.extract(image_paths)
    db.add_log("INFO", f"Processed {len(image_paths)} reference images.")
    return {"uploaded": len(image_paths), "style_profile": profile}


@app.get("/api/queue")
def get_queue() -> dict[str, Any]:
    return {"items": db.list_drafts(status="pending")}


@app.post("/api/approve/{draft_id}")
def approve_draft(draft_id: int) -> dict[str, Any]:
    draft = db.get_draft(draft_id)
    if not draft:
        raise HTTPException(status_code=404, detail="Draft not found.")
    if draft["status"] != "pending":
        raise HTTPException(status_code=400, detail=f"Draft is {draft['status']} not pending.")

    db.update_draft(draft_id, status="approved")
    agent.submit_approval(draft_id)
    return {"ok": True, "draft_id": draft_id, "status": "approved"}


@app.post("/api/reject/{draft_id}")
def reject_draft(draft_id: int) -> dict[str, Any]:
    draft = db.get_draft(draft_id)
    if not draft:
        raise HTTPException(status_code=404, detail="Draft not found.")
    db.update_draft(draft_id, status="rejected")
    db.add_log("INFO", f"Draft {draft_id} rejected by user.")
    return {"ok": True, "draft_id": draft_id, "status": "rejected"}


@app.patch("/api/edit/{draft_id}")
def edit_draft(draft_id: int, payload: EditDraftPayload) -> dict[str, Any]:
    draft = db.get_draft(draft_id)
    if not draft:
        raise HTTPException(status_code=404, detail="Draft not found.")
    db.update_draft(draft_id, text=payload.text)
    db.add_log("INFO", f"Draft {draft_id} edited by user.")
    return {"ok": True, "draft_id": draft_id}


@app.post("/api/config")
def save_config(payload: ConfigPayload) -> dict[str, Any]:
    config = agent.update_config(payload.model_dump())
    return {"ok": True, "config": config}


@app.post("/api/agent/start")
def start_agent() -> dict[str, Any]:
    agent.start()
    return {"ok": True, "running": agent.is_running(), "paused": agent.is_paused()}


@app.post("/api/agent/pause")
def pause_agent() -> dict[str, Any]:
    agent.pause()
    return {"ok": True, "running": agent.is_running(), "paused": agent.is_paused()}


@app.get("/api/log")
async def stream_logs() -> StreamingResponse:
    async def event_generator():
        last_id = 0
        while True:
            logs = db.list_logs(after_id=last_id, limit=50)
            for item in logs:
                last_id = item["id"]
                yield f"data: {json.dumps(item)}\n\n"
            await asyncio.sleep(1)

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
