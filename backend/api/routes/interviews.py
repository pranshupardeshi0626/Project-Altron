from fastapi import APIRouter, Depends, File, Query, UploadFile, status
from sqlalchemy.orm import Session

from backend.api.deps import get_interview_or_404
from backend.core.config import settings
from backend.core.exceptions import (
    AIResponseParseError,
    AIServiceUnavailableError,
    ConflictError,
    ResourceNotFoundError,
    ValidationError,
)
from backend.db import models
from backend.db.session import get_db
from backend.repositories import interview_repo
from backend.schemas.common import DifficultyLevel
from backend.schemas.interview import (
    AnswerSubmit,
    AnswerSubmitResponse,
    CandidateReportResponse,
    EvaluationOut,
    GenerateQuestionsResponse,
    InterviewCreate,
    InterviewOut,
    InterviewStateResponse,
    QualityReportResponse,
    QuestionOut,
    SearchResponse,
    UploadDocumentsResponse,
)
from backend.services import (
    document_service,
    question_service,
    report_service,
    session_service,
    vector_store,
)

router = APIRouter(prefix="/interviews", tags=["interviews"])


@router.post("/", response_model=InterviewOut, status_code=status.HTTP_201_CREATED)
def create_interview(
    interview: InterviewCreate,
    db: Session = Depends(get_db),
) -> models.Interview:
    return interview_repo.create_interview(db, interview)


@router.get("/", response_model=list[InterviewOut])
def list_interviews(
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=100, ge=1, le=200),
    db: Session = Depends(get_db),
) -> list[models.Interview]:
    return interview_repo.get_interviews(db, skip=skip, limit=limit)


@router.get("/{interview_id}", response_model=InterviewOut)
def get_interview(
    db_interview: models.Interview = Depends(get_interview_or_404),
) -> models.Interview:
    return db_interview


@router.post("/{interview_id}/upload", response_model=UploadDocumentsResponse)
async def upload_documents(
    interview_id: int,
    jd_file: UploadFile | None = File(default=None),
    syllabus_file: UploadFile | None = File(default=None),
    db_interview: models.Interview = Depends(get_interview_or_404),
    db: Session = Depends(get_db),
) -> UploadDocumentsResponse:
    if jd_file is None and syllabus_file is None:
        raise ValidationError("Provide at least one file (`jd_file` or `syllabus_file`).")

    jd_path: str | None = None
    syllabus_path: str | None = None
    jd_chunks = 0
    syllabus_chunks = 0

    if jd_file is not None:
        saved_jd = await document_service.save_upload_file(db_interview.interview_id, jd_file, "jd")
        jd_path = str(saved_jd)
        jd_chunks = vector_store.process_document(db_interview.interview_id, saved_jd, "jd")

    if syllabus_file is not None:
        saved_syllabus = await document_service.save_upload_file(
            db_interview.interview_id, syllabus_file, "syllabus"
        )
        syllabus_path = str(saved_syllabus)
        syllabus_chunks = vector_store.process_document(
            db_interview.interview_id, saved_syllabus, "syllabus"
        )

    updated = interview_repo.set_interview_files(db, interview_id, jd_path, syllabus_path)
    return UploadDocumentsResponse(
        interview=InterviewOut.model_validate(updated),
        jd_chunks_stored=jd_chunks,
        syllabus_chunks_stored=syllabus_chunks,
    )


@router.get("/{interview_id}/search", response_model=SearchResponse)
def search_knowledge_base(
    query: str = Query(..., min_length=1, max_length=500),
    n_results: int = Query(default=5, ge=1, le=20),
    db_interview: models.Interview = Depends(get_interview_or_404),
) -> SearchResponse:
    results = vector_store.query_knowledge_base(db_interview.interview_id, query, n_results)
    return SearchResponse(query=query, results=results)


@router.post("/{interview_id}/generate-questions", response_model=GenerateQuestionsResponse)
def generate_interview_questions(
    topic: str = Query(..., min_length=1, max_length=200),
    difficulty: DifficultyLevel = Query(default="intermediate"),
    num_questions: int = Query(default=3, ge=1, le=20),
    db_interview: models.Interview = Depends(get_interview_or_404),
    db: Session = Depends(get_db),
) -> GenerateQuestionsResponse:
    clean_topic = topic.strip()
    existing = interview_repo.get_questions_for_interview(db, db_interview.interview_id)
    cross_avoid = interview_repo.get_recent_questions_across_interviews(
        db,
        exclude_interview_id=db_interview.interview_id,
        role=db_interview.role,
        topic=clean_topic,
    )
    questions = question_service.generate_questions(
        db_interview.interview_id,
        clean_topic,
        difficulty,
        num_questions,
        avoid_questions=[q.question_text for q in existing],
        cross_interview_avoid=cross_avoid,
        role=db_interview.role,
    )
    return GenerateQuestionsResponse(
        topic=clean_topic,
        difficulty=difficulty,
        questions=questions,
    )


@router.post("/{interview_id}/start", response_model=QuestionOut)
def start_interview(
    topic: str = Query(..., min_length=1, max_length=200),
    db_interview: models.Interview = Depends(get_interview_or_404),
    db: Session = Depends(get_db),
) -> QuestionOut:
    if interview_repo.get_questions_for_interview(db, db_interview.interview_id):
        raise ConflictError(
            "This interview has already started. Use the resume endpoint to continue it."
        )

    clean_topic = topic.strip()
    cross_avoid = interview_repo.get_recent_questions_across_interviews(
        db,
        exclude_interview_id=db_interview.interview_id,
        role=db_interview.role,
        topic=clean_topic,
    )
    try:
        questions = question_service.generate_questions(
            db_interview.interview_id,
            clean_topic,
            "beginner",
            num_questions=1,
            cross_interview_avoid=cross_avoid,
            role=db_interview.role,
        )
    except AIServiceUnavailableError:
        raise
    except Exception as exc:
        raise AIServiceUnavailableError() from exc

    if not questions or questions[0].get("parse_error"):
        raise AIResponseParseError("Failed to generate a valid starting question.")

    first_q = questions[0]
    db_question = interview_repo.create_question(
        db,
        interview_id=db_interview.interview_id,
        question_text=first_q["question"],
        topic=first_q.get("topic", clean_topic),
        difficulty=first_q.get("difficulty", "beginner"),
        question_order=1,
    )
    return QuestionOut.model_validate(db_question)


@router.post("/{interview_id}/submit-answer", response_model=AnswerSubmitResponse)
def submit_answer(
    submission: AnswerSubmit,
    db_interview: models.Interview = Depends(get_interview_or_404),
    db: Session = Depends(get_db),
) -> AnswerSubmitResponse:
    """
    Save the answer first, then evaluate and generate the next question.
    If an AI step fails, the answer remains safely stored for `/resume`.
    """
    db_question = interview_repo.get_question(db, submission.question_id)
    if not db_question or db_question.interview_id != db_interview.interview_id:
        raise ResourceNotFoundError("Question not found for this interview")

    if db_question.answer is None:
        interview_repo.create_answer(
            db,
            question_id=submission.question_id,
            answer_text=submission.answer_text,
            time_taken_seconds=submission.time_taken_seconds,
        )
        db.refresh(db_question)

    is_last = db_question.question_order >= db_interview.total_questions

    db_eval = session_service.evaluate_saved_answer(db, db_question)
    evaluation_out = EvaluationOut.model_validate(db_eval) if db_eval is not None else None

    if is_last:
        if db_eval is None:
            return AnswerSubmitResponse(
                status="saved_pending_evaluation",
                message=(
                    f"Your answer is saved. {settings.BOT_NAME} is busy right now, "
                    "so it will be evaluated when you resume."
                ),
                evaluation=None,
                interview_complete=False,
                next_question=None,
            )
        return AnswerSubmitResponse(
            status="ok",
            message="Interview complete.",
            evaluation=evaluation_out,
            interview_complete=True,
            next_question=None,
        )

    # Even if evaluation failed, still generate and persist the next question so the interview continues.
    next_question = session_service.create_next_question(db, db_interview, db_question, db_eval)
    if next_question is None:
        if db_eval is None:
            return AnswerSubmitResponse(
                status="saved_pending_evaluation",
                message=(
                    f"Your answer is saved. {settings.BOT_NAME} is busy right now, "
                    "so evaluation and the next question will resume shortly."
                ),
                evaluation=None,
                interview_complete=False,
                next_question=None,
            )
        return AnswerSubmitResponse(
            status="saved_pending_next_question",
            message=(
                f"Your answer is saved and evaluated by {settings.BOT_NAME}. "
                "The next question could not be generated yet, so resume to continue."
            ),
            evaluation=evaluation_out,
            interview_complete=False,
            next_question=None,
        )

    next_question_out = QuestionOut.model_validate(next_question)
    if db_eval is None:
        return AnswerSubmitResponse(
            status="saved_pending_evaluation_continued",
            message=(
                f"Your answer is saved, though {settings.BOT_NAME} could not evaluate it right now. "
                "It will be evaluated later — continuing with the next question."
            ),
            evaluation=None,
            interview_complete=False,
            next_question=next_question_out,
        )

    return AnswerSubmitResponse(
        status="ok",
        message="",
        evaluation=evaluation_out,
        interview_complete=False,
        next_question=next_question_out,
    )


@router.post("/{interview_id}/resume", response_model=InterviewStateResponse)
def resume_interview(
    db_interview: models.Interview = Depends(get_interview_or_404),
    db: Session = Depends(get_db),
) -> InterviewStateResponse:
    """Complete any interrupted AI step (including earlier pending evaluations) and return state."""
    questions = interview_repo.get_questions_for_interview(db, db_interview.interview_id)
    for q in questions:
        if q.answer is not None and q.answer.evaluation is None:
            session_service.evaluate_saved_answer(db, q)

    if questions:
        last = questions[-1]
        if last.answer is not None and last.question_order < db_interview.total_questions:
            session_service.create_next_question(db, db_interview, last, last.answer.evaluation)

    state = session_service.build_state(db, db_interview)
    return InterviewStateResponse.model_validate(state)


@router.get("/{interview_id}/state", response_model=InterviewStateResponse)
def get_interview_state(
    db_interview: models.Interview = Depends(get_interview_or_404),
    db: Session = Depends(get_db),
) -> InterviewStateResponse:
    """Read-only view of the current interview state without calling the AI."""
    state = session_service.build_state(db, db_interview)
    return InterviewStateResponse.model_validate(state)


@router.get("/{interview_id}/report/candidate", response_model=CandidateReportResponse)
def get_candidate_report(
    db_interview: models.Interview = Depends(get_interview_or_404),
    db: Session = Depends(get_db),
) -> CandidateReportResponse:
    report = report_service.generate_candidate_report(db, db_interview.interview_id)
    return CandidateReportResponse.model_validate(report)


@router.get("/{interview_id}/report/quality", response_model=QualityReportResponse)
def get_interview_quality_report(
    db_interview: models.Interview = Depends(get_interview_or_404),
    db: Session = Depends(get_db),
) -> QualityReportResponse:
    report = report_service.generate_interview_quality_report(db, db_interview.interview_id)
    return QualityReportResponse.model_validate(report)
