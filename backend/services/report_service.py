from collections import defaultdict

from sqlalchemy.orm import Session

from backend.repositories import interview_repo
from backend.services import session_service

_DIFFICULTY_RANK = {"beginner": 1, "intermediate": 2, "advanced": 3}


def generate_candidate_report(db: Session, interview_id: int) -> dict:
    """
    Build a candidate performance report covering every asked question.
    Saved answers without evaluations are evaluated on-demand if AI is available.
    """
    db_interview = interview_repo.get_interview(db, interview_id)
    questions = interview_repo.get_questions_for_interview(db, interview_id)

    topic_scores: dict[str, list[float]] = defaultdict(list)
    all_scores: list[float] = []
    missing_concepts_all: list[str] = []
    highest_difficulty_reached = "beginner"

    timeline = []
    pending_evaluation = 0
    unanswered = 0

    for q in questions:
        entry = {
            "question_order": q.question_order,
            "question": q.question_text,
            "difficulty": q.difficulty,
            "answer": None,
            "score": None,
            "knowledge_level": None,
            "feedback": None,
            "status": "not_answered",
        }

        if q.answer is None:
            unanswered += 1
            timeline.append(entry)
            continue

        entry["answer"] = q.answer.answer_text

        ev = q.answer.evaluation or session_service.evaluate_saved_answer(db, q)
        if ev is None:
            pending_evaluation += 1
            entry["status"] = "pending_evaluation"
            timeline.append(entry)
            continue

        score = ev.score if ev.score is not None else 0.0
        all_scores.append(score)
        topic_scores[q.topic or "General"].append(score)

        if ev.missing_concepts and ev.missing_concepts.strip().lower() != "none":
            missing_concepts_all.extend(
                concept.strip()
                for concept in ev.missing_concepts.split(",")
                if concept.strip()
            )

        if _DIFFICULTY_RANK.get(q.difficulty or "", 0) > _DIFFICULTY_RANK.get(
            highest_difficulty_reached, 0
        ):
            highest_difficulty_reached = q.difficulty or highest_difficulty_reached

        entry["score"] = score
        entry["knowledge_level"] = ev.knowledge_level
        entry["feedback"] = ev.feedback
        entry["status"] = "evaluated"
        timeline.append(entry)

    overall_score = round(sum(all_scores) / len(all_scores), 1) if all_scores else 0.0

    topic_breakdown = {
        topic: round(sum(scores) / len(scores), 1) for topic, scores in topic_scores.items()
    }

    strengths = [topic for topic, avg in topic_breakdown.items() if avg >= 70]
    weaknesses = [topic for topic, avg in topic_breakdown.items() if avg < 50]

    total_planned = db_interview.total_questions if db_interview else len(questions)
    report_complete = (
        pending_evaluation == 0 and unanswered == 0 and len(questions) >= total_planned
    )

    unique_focus_areas = list(dict.fromkeys(missing_concepts_all))[:5]

    return {
        "interview_id": interview_id,
        "report_complete": report_complete,
        "total_questions_planned": total_planned,
        "questions_asked": len(questions),
        "questions_evaluated": len(all_scores),
        "questions_pending_evaluation": pending_evaluation,
        "questions_unanswered": unanswered,
        "overall_score": overall_score,
        "topic_breakdown": topic_breakdown,
        "strengths": strengths,
        "weaknesses": weaknesses,
        "highest_difficulty_reached": highest_difficulty_reached,
        "recommended_focus_areas": unique_focus_areas,
        "timeline": timeline,
    }


def generate_interview_quality_report(db: Session, interview_id: int) -> dict:
    """Assess interview quality metrics: difficulty spread, topic coverage, and repetition."""
    questions = interview_repo.get_questions_for_interview(db, interview_id)
    total = len(questions)

    if total == 0:
        return {
            "interview_id": interview_id,
            "total_questions_asked": 0,
            "difficulty_distribution": {},
            "topics_covered": [],
            "repeated_questions": 0,
            "adaptive_behavior_detected": False,
            "message": "No questions found for this interview.",
        }

    difficulty_counts: dict[str, int] = defaultdict(int)
    topics_covered: list[str] = []
    question_texts: list[str] = []

    for q in questions:
        difficulty_counts[q.difficulty or "unknown"] += 1
        topic = q.topic or "General"
        if topic not in topics_covered:
            topics_covered.append(topic)
        question_texts.append(q.question_text.strip().lower())

    difficulty_distribution = {
        level: round((count / total) * 100, 1) for level, count in difficulty_counts.items()
    }
    repeated_questions = total - len(set(question_texts))

    return {
        "interview_id": interview_id,
        "total_questions_asked": total,
        "difficulty_distribution": difficulty_distribution,
        "topics_covered": topics_covered,
        "repeated_questions": repeated_questions,
        "adaptive_behavior_detected": len(difficulty_counts) > 1,
    }
