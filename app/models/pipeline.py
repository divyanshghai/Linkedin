from pydantic import BaseModel, Field


class PipelineRequest(BaseModel):
    topic: str = Field(..., description="Primary topic for infographic generation.")


class PipelineResponse(BaseModel):
    status: str = Field(..., description="Pipeline execution status.")
    message: str = Field(..., description="Human-readable response detail.")
