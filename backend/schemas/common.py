from typing import Literal
from pydantic import BaseModel

DifficultyLevel = Literal["beginner", "intermediate", "advanced"]


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str
    llm_provider: str


class ReadinessResponse(BaseModel):
    status: str
    database: str
