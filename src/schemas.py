"""Shared pydantic schemas so each agent's output has a predictable, validated
shape that the next agent (and the orchestrator) can rely on."""
from typing import Literal

from pydantic import BaseModel, Field


class ResumeReview(BaseModel):
    candidate_name: str
    years_experience: float = Field(ge=0)
    key_skills: list[str]
    strengths: list[str]
    gaps: list[str]
    fit_score: int = Field(ge=0, le=100, description="0-100 fit against the job description")


class InterviewQuestions(BaseModel):
    technical_questions: list[str] = Field(min_length=1)
    behavioral_questions: list[str] = Field(min_length=1)
    rationale: str


class Evaluation(BaseModel):
    technical_score: int = Field(ge=0, le=100)
    communication_score: int = Field(ge=0, le=100)
    culture_fit_score: int = Field(ge=0, le=100)
    notes: str


class FinalRecommendation(BaseModel):
    decision: Literal["advance", "reject", "hold"]
    summary: str
    risks: list[str]


class BiasReview(BaseModel):
    flagged: bool
    concerns: list[str] = Field(
        default_factory=list,
        description="Specific phrases or patterns of concern, empty if flagged=False",
    )
    suggested_rewrite: str | None = Field(
        default=None, description="A neutral rewrite, only when flagged=True"
    )
