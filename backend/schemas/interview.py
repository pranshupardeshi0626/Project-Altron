from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class InterviewCreate(BaseModel):
    title: str = Field(..., min_length=1, max_length=200)
    role: str = Field(..., min_length=1, max_length=120)
    experience_level: str = Field(..., min_length=1, max_length=60)
    duration_minutes: int = Field(..., ge=1, le=240)
    total_questions: int = Field(..., ge=1, le=50)

    @field_validator("title", "role", "experience_level")
    @classmethod
    def _strip_non_empty(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Field cannot be blank")
        return stripped


class InterviewOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    interview_id: int
    title: str
    role: str
    experience_level: str
    duration_minutes: int
    total_questions: int
    jd_file_path: str | None = None
    syllabus_file_path: str | None = None
    created_at: datetime


class QuestionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    question_id: int
    interview_id: int
    question_text: str
    topic: str | None = None
    difficulty: str | None = None
    question_order: int
    created_at: datetime


class AnswerSubmit(BaseModel):
    question_id: int = Field(..., ge=1)
    answer_text: str = Field(..., min_length=1, max_length=20000)
    time_taken_seconds: int | None = Field(default=None, ge=0, le=86400)

    @field_validator("answer_text")
    @classmethod
    def _strip_answer(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Answer text cannot be blank")
        return stripped


class EvaluationOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    evaluation_id: int
    answer_id: int
    score: float | None = None
    knowledge_level: str | None = None
    confidence: str | None = None
    missing_concepts: str | None = None
    feedback: str | None = None
    next_difficulty: str | None = None
    created_at: datetime


class UploadDocumentsResponse(BaseModel):
    interview: InterviewOut
    jd_chunks_stored: int
    syllabus_chunks_stored: int


class SearchResponse(BaseModel):
    query: str
    results: list[str]


class GeneratedQuestionItem(BaseModel):
    question: str
    topic: str
    difficulty: str
    parse_error: bool = False


class GenerateQuestionsResponse(BaseModel):
    topic: str
    difficulty: str
    questions: list[dict[str, Any]]


class AnswerSubmitResponse(BaseModel):
    status: Literal[
        "ok",
        "saved_pending_evaluation",
        "saved_pending_evaluation_continued",
        "saved_pending_next_question",
    ]
    message: str
    evaluation: EvaluationOut | None = None
    interview_complete: bool
    next_question: QuestionOut | None = None


class InterviewHistoryItem(BaseModel):
    question_id: int
    question: str
    difficulty: str | None = None
    answer: str
    evaluation: EvaluationOut | None = None


class InterviewStateResponse(BaseModel):
    interview_id: int
    bot_name: str = "Altron"
    status: Literal[
        "not_started",
        "awaiting_answer",
        "pending_evaluation",
        "needs_next_question",
        "complete",
    ]
    total_questions: int
    current_question: QuestionOut | None = None
    history: list[InterviewHistoryItem]


class TimelineEntry(BaseModel):
    question_order: int
    question: str
    difficulty: str | None = None
    answer: str | None = None
    score: float | None = None
    knowledge_level: str | None = None
    feedback: str | None = None
    status: Literal["not_answered", "pending_evaluation", "evaluated"]


class CandidateReportResponse(BaseModel):
    interview_id: int
    report_complete: bool
    total_questions_planned: int
    questions_asked: int
    questions_evaluated: int
    questions_pending_evaluation: int
    questions_unanswered: int
    overall_score: float
    topic_breakdown: dict[str, float]
    strengths: list[str]
    weaknesses: list[str]
    highest_difficulty_reached: str
    recommended_focus_areas: list[str]
    timeline: list[TimelineEntry]


class QualityReportResponse(BaseModel):
    interview_id: int
    total_questions_asked: int = 0
    difficulty_distribution: dict[str, float] = Field(default_factory=dict)
    topics_covered: list[str] = Field(default_factory=list)
    repeated_questions: int = 0
    adaptive_behavior_detected: bool = False
    message: str | None = None
