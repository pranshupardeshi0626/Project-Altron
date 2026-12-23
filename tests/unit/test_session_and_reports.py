import unittest
from unittest.mock import patch

from backend.repositories import interview_repo
from backend.schemas.interview import InterviewCreate
from backend.services import report_service, session_service
from tests.helpers import create_test_session_factory


class TestSessionAndReports(unittest.TestCase):
    def setUp(self) -> None:
        self.engine, self.SessionLocal = create_test_session_factory()
        self.db = self.SessionLocal()
        self.interview = interview_repo.create_interview(
            self.db,
            InterviewCreate(
                title="ML Engineer",
                role="ML Engineer",
                experience_level="Mid",
                duration_minutes=30,
                total_questions=2,
            ),
        )

    def tearDown(self) -> None:
        self.db.close()
        self.engine.dispose()

    def test_build_state_progresses_through_all_statuses(self) -> None:
        state = session_service.build_state(self.db, self.interview)
        self.assertEqual(state["status"], "not_started")

        q1 = interview_repo.create_question(
            self.db, self.interview.interview_id, "What is PCA?", "ML", "beginner", 1
        )
        state = session_service.build_state(self.db, self.interview)
        self.assertEqual(state["status"], "awaiting_answer")
        self.assertEqual(state["current_question"]["question_id"], q1.question_id)

        a1 = interview_repo.create_answer(self.db, q1.question_id, "Dimensionality reduction", 30)
        self.db.expire_all()
        state = session_service.build_state(self.db, self.interview)
        self.assertEqual(state["status"], "pending_evaluation")

        interview_repo.create_evaluation(
            self.db,
            a1.answer_id,
            {
                "score": 85.0,
                "knowledge_level": "intermediate",
                "confidence": "high",
                "missing_concepts": "eigenvalues",
                "feedback": "Strong summary.",
                "next_difficulty": "intermediate",
            },
        )
        self.db.expire_all()
        state = session_service.build_state(self.db, self.interview)
        self.assertEqual(state["status"], "needs_next_question")

        q2 = interview_repo.create_question(
            self.db, self.interview.interview_id, "How are components ordered?", "ML", "intermediate", 2
        )
        a2 = interview_repo.create_answer(self.db, q2.question_id, "By descending eigenvalue", 25)
        interview_repo.create_evaluation(
            self.db,
            a2.answer_id,
            {
                "score": 90.0,
                "knowledge_level": "advanced",
                "confidence": "high",
                "missing_concepts": "none",
                "feedback": "Exact.",
                "next_difficulty": "advanced",
            },
        )
        self.db.expire_all()
        state = session_service.build_state(self.db, self.interview)
        self.assertEqual(state["status"], "complete")

    @patch("backend.services.evaluation_service.evaluate_answer")
    def test_candidate_and_quality_reports(self, mock_eval) -> None:
        mock_eval.return_value = {
            "score": 40.0,
            "knowledge_level": "beginner",
            "confidence": "low",
            "missing_concepts": "variance, eigenvectors",
            "feedback": "Needs more depth.",
            "next_difficulty": "beginner",
        }

        q1 = interview_repo.create_question(
            self.db, self.interview.interview_id, "What is PCA?", "PCA", "beginner", 1
        )
        interview_repo.create_answer(self.db, q1.question_id, "A technique", 10)
        q2 = interview_repo.create_question(
            self.db, self.interview.interview_id, "Explain SQL joins.", "SQL", "intermediate", 2
        )
        a2 = interview_repo.create_answer(self.db, q2.question_id, "Combine tables", 15)
        interview_repo.create_evaluation(
            self.db,
            a2.answer_id,
            {
                "score": 80.0,
                "knowledge_level": "intermediate",
                "confidence": "high",
                "missing_concepts": "none",
                "feedback": "Good.",
                "next_difficulty": "advanced",
            },
        )
        self.db.expire_all()

        candidate = report_service.generate_candidate_report(self.db, self.interview.interview_id)
        self.assertTrue(candidate["report_complete"])
        self.assertEqual(candidate["overall_score"], 60.0)
        self.assertEqual(candidate["strengths"], ["SQL"])
        self.assertEqual(candidate["weaknesses"], ["PCA"])
        self.assertEqual(candidate["highest_difficulty_reached"], "intermediate")
        self.assertEqual(candidate["recommended_focus_areas"], ["variance", "eigenvectors"])

        quality = report_service.generate_interview_quality_report(
            self.db, self.interview.interview_id
        )
        self.assertEqual(quality["total_questions_asked"], 2)
        self.assertEqual(quality["repeated_questions"], 0)
        self.assertTrue(quality["adaptive_behavior_detected"])

    @patch("backend.services.question_service.generate_questions")
    def test_pivots_topic_after_consecutive_low_scores(self, mock_gen) -> None:
        interview = interview_repo.create_interview(
            self.db,
            InterviewCreate(
                title="Data Scientist",
                role="Data Scientist",
                experience_level="Junior",
                duration_minutes=30,
                total_questions=3,
            ),
        )
        q1 = interview_repo.create_question(
            self.db, interview.interview_id, "What is PCA?", "PCA", "beginner", 1
        )
        a1 = interview_repo.create_answer(self.db, q1.question_id, "I don't know", 5)
        interview_repo.create_evaluation(
            self.db,
            a1.answer_id,
            {
                "score": 20.0,
                "knowledge_level": "beginner",
                "confidence": "low",
                "missing_concepts": "dimensionality reduction",
                "feedback": "Missed basics.",
                "next_difficulty": "beginner",
            },
        )
        q2 = interview_repo.create_question(
            self.db, interview.interview_id, "Why center data before PCA?", "PCA", "beginner", 2
        )
        a2 = interview_repo.create_answer(self.db, q2.question_id, "Not sure", 5)
        ev2 = interview_repo.create_evaluation(
            self.db,
            a2.answer_id,
            {
                "score": 25.0,
                "knowledge_level": "beginner",
                "confidence": "low",
                "missing_concepts": "mean centering",
                "feedback": "Still unfamiliar.",
                "next_difficulty": "beginner",
            },
        )
        self.db.expire_all()

        mock_gen.return_value = [
            {
                "question": "What is the difference between precision and recall?",
                "topic": "Model Evaluation",
                "difficulty": "beginner",
            }
        ]
        q3 = session_service.create_next_question(self.db, interview, q2, ev2)
        self.assertIsNotNone(q3)
        self.assertEqual(q3.topic, "Model Evaluation")
        self.assertTrue(mock_gen.call_args.kwargs["pivot_topic"])


if __name__ == "__main__":
    unittest.main()
