import unittest
from unittest.mock import patch

from backend.services import evaluation_service, question_service


class TestEvaluationAndQuestions(unittest.TestCase):
    def test_compute_next_difficulty_transitions(self) -> None:
        self.assertEqual(evaluation_service.compute_next_difficulty(85, "beginner"), "intermediate")
        self.assertEqual(evaluation_service.compute_next_difficulty(95, "advanced"), "advanced")
        self.assertEqual(evaluation_service.compute_next_difficulty(65, "intermediate"), "intermediate")
        self.assertEqual(evaluation_service.compute_next_difficulty(30, "intermediate"), "beginner")
        self.assertEqual(evaluation_service.compute_next_difficulty(20, "beginner"), "beginner")

    @patch("backend.services.vector_store.query_knowledge_base", return_value=["PCA context"])
    @patch("backend.services.llm_client.call_llm")
    def test_evaluate_answer_normalizes_values(self, mock_call, _mock_rag) -> None:
        mock_call.return_value = (
            '{"score": 120, "knowledge_level": "EXPERT", '
            '"confidence": "HIGH", "missing_concepts": "none", '
            '"feedback": "Great answer."}'
        )
        res = evaluation_service.evaluate_answer(1, "What is PCA?", "Variance projection", "beginner")
        self.assertEqual(res["score"], 100.0)
        self.assertEqual(res["knowledge_level"], "intermediate")
        self.assertEqual(res["confidence"], "high")
        self.assertEqual(res["next_difficulty"], "intermediate")
        self.assertIn("You are Altron", mock_call.call_args.args[0])

    @patch("backend.services.vector_store.query_knowledge_base", return_value=[])
    @patch("backend.services.llm_client.call_llm", return_value="not valid json")
    def test_evaluate_answer_parse_fallback(self, _mock_call, _mock_rag) -> None:
        res = evaluation_service.evaluate_answer(1, "Q", "A", "intermediate")
        self.assertEqual(res["score"], 50.0)
        self.assertEqual(res["next_difficulty"], "intermediate")
        self.assertEqual(res["missing_concepts"], "unable to parse AI response")

    @patch("backend.services.vector_store.query_knowledge_base", return_value=["SQL joins"])
    @patch("backend.services.llm_client.call_llm")
    def test_generate_questions_includes_avoid_list(self, mock_call, _mock_rag) -> None:
        mock_call.return_value = (
            '[{"question": "Explain LEFT JOIN.", "topic": "SQL", "difficulty": "beginner"}]'
        )
        questions = question_service.generate_questions(
            interview_id=1,
            topic="SQL",
            difficulty="beginner",
            num_questions=1,
            avoid_questions=["What is an INNER JOIN?"],
        )
        self.assertEqual(len(questions), 1)
        self.assertEqual(questions[0]["question"], "Explain LEFT JOIN.")
        prompt_sent = mock_call.call_args.args[0]
        self.assertIn("What is an INNER JOIN?", prompt_sent)
        self.assertIn("You are Altron", prompt_sent)

    @patch("backend.services.vector_store.query_knowledge_base", return_value=["PCA context"])
    @patch("backend.services.llm_client.call_llm")
    def test_generate_questions_filters_cross_interview_duplicates(self, mock_call, _mock_rag) -> None:
        mock_call.return_value = (
            '['
            '{"question": "What is PCA and why is it used?", "topic": "PCA", "difficulty": "beginner"}, '
            '{"question": "How does standardization affect PCA components?", "topic": "PCA", "difficulty": "beginner"}'
            ']'
        )
        questions = question_service.generate_questions(
            interview_id=2,
            topic="PCA",
            difficulty="beginner",
            num_questions=1,
            cross_interview_avoid=["What is PCA and why is it used?"],
        )
        self.assertEqual(len(questions), 1)
        self.assertEqual(
            questions[0]["question"],
            "How does standardization affect PCA components?",
        )

    @patch("backend.services.vector_store.query_knowledge_base", return_value=["PCA context"])
    @patch("backend.services.llm_client.call_llm")
    def test_generate_questions_retries_when_all_candidates_collide(self, mock_call, _mock_rag) -> None:
        mock_call.side_effect = [
            '[{"question": "What is PCA?", "topic": "PCA", "difficulty": "beginner"}]',
            '[{"question": "Give an example of using PCA on tabular features.", "topic": "PCA", "difficulty": "beginner"}]',
        ]
        questions = question_service.generate_questions(
            interview_id=2,
            topic="PCA",
            difficulty="beginner",
            num_questions=1,
            cross_interview_avoid=["What is PCA?"],
        )
        self.assertEqual(mock_call.call_count, 2)
        self.assertEqual(
            questions[0]["question"],
            "Give an example of using PCA on tabular features.",
        )

    @patch("backend.services.vector_store.query_knowledge_base", return_value=["PCA context"])
    @patch("backend.services.llm_client.call_llm")
    def test_evaluate_answer_normalizes_fallback_model_quirks(self, mock_call, _mock_rag) -> None:
        # Simulate a fallback model returning string score, list missing_concepts, and stale next_difficulty
        mock_call.return_value = (
            '{"score": "85/100", "knowledge_level": "Intermediate", '
            '"confidence": "HIGH", "missing_concepts": ["eigenvectors", "variance"], '
            '"feedback": "Solid answer.", "next_difficulty": "beginner"}'
        )
        res = evaluation_service.evaluate_answer(1, "What is PCA?", "Projects onto PCs.", "beginner")
        self.assertEqual(res["score"], 85.0)
        self.assertEqual(res["missing_concepts"], "eigenvectors, variance")
        self.assertEqual(res["next_difficulty"], "intermediate")

    @patch("backend.services.vector_store.query_knowledge_base", return_value=["SQL context"])
    @patch("backend.services.llm_client.call_llm")
    def test_generate_questions_unwraps_object_wrapped_list(self, mock_call, _mock_rag) -> None:
        mock_call.return_value = (
            '{"questions": [{"question": "What is a CTE?", "topic": "SQL", "difficulty": "intermediate"}]}'
        )
        questions = question_service.generate_questions(1, "SQL", "intermediate", num_questions=1)
        self.assertEqual(len(questions), 1)
        self.assertEqual(questions[0]["question"], "What is a CTE?")


if __name__ == "__main__":
    unittest.main()
