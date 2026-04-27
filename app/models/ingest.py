from pydantic import BaseModel, Field


class IngestResponse(BaseModel):
    session_id: str = Field(..., description="Unique upload session identifier.")
    saved_file_paths: list[str] = Field(
        ..., description="Absolute paths for processed files saved on disk."
    )
