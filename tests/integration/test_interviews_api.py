from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from backend.core.config import settings
from backend.core.exceptions import AIServiceUnavailableError
from backend.db.session import get_db
from backend.main import create_app
from backend.services import llm_client, vector_store
from tests.helpers import create_test_session_factory, override_get_db


class TestInterviewsApiIntegration(unittest.TestCase):
    def setUp(self) -> None:
        llm_client.reset_client()
        llm_client.reset_model_state()
        self.engine, self.SessionLocal = create_test_session_factory()
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.orig_upload_dir = settings.UPLOAD_DIR
        self.orig_chroma_path = settings.CHROMA_PATH
        self.orig_auto_create = settings.AUTO_CREATE_TABLES

        settings.UPLOAD_DIR = Path(self.tmp_dir.name) / "uploads"
        settings.CHROMA_PATH = Path(self.tmp_dir.name) / "chroma"
        settings.AUTO_CREATE_TABLES = False

        self.app = create_app()

        def _get_test_db():
            yield from override_get_db(self.SessionLocal)

        self.app.dependency_overrides[get_db] = _get_test_db
        self.client = TestClient(self.app)

    def tearDown(self) -> None:
        self.app.dependency_overrides.clear()
        vector_store.reset_chroma_client()
        llm_client.reset_client()
        llm_client.reset_model_state()
        settings.UPLOAD_DIR = self.orig_upload_dir
        settings.CHROMA_PATH = self.orig_chroma_path
        settings.AUTO_CREATE_TABLES = self.orig_auto_create
        self.tmp_dir.cleanup()
        self.engine.dispose()

    def test_health_endpoints(self) -> None:
        root_resp = self.client.get("/")
        self.assertEqual(root_resp.status_code, 200)
        self.assertEqual(root_resp.json()["message"], "Adaptive AI Interview Platform")
        self.assertIn("X-Request-ID", root_resp.headers)

        health_resp = self.client.get("/health")
        self.assertEqual(health_resp.status_code, 200)
        self.assertEqual(health_resp.json()["status"], "ok")
        self.assertEqual(health_resp.json()["service"], "Adaptive AI Interview Platform")
        self.assertIn(health_resp.json()["llm_provider"], ("bedrock", "gemini"))

    def test_full_interview_lifecycle_and_recovery(self) -> None:
        # 1. Create interview
        create_resp = self.client.post(
            "/interviews/",
            json={
                "title": "Backend Engineer",
                "role": "Python Developer",
                "experience_level": "Mid",
                "duration_minutes": 30,
                "total_questions": 2,
            },
        )
        self.assertEqual(create_resp.status_code, 201)
        interview_id = create_resp.json()["interview_id"]

        # 2. Upload document (mock embedding/vector store indexing to stay fast & offline)
        with patch("backend.services.vector_store.process_document", return_value=4):
            upload_resp = self.client.post(
                f"/interviews/{interview_id}/upload",
                files={"jd_file": ("jd.txt", b"FastAPI, PostgreSQL, and RAG pipelines.", "text/plain")},
            )
        self.assertEqual(upload_resp.status_code, 200)
        self.assertEqual(upload_resp.json()["jd_chunks_stored"], 4)

        # Bad upload extension rejected
        bad_upload = self.client.post(
            f"/interviews/{interview_id}/upload",
            files={"jd_file": ("bad.exe", b"binary", "application/octet-stream")},
        )
        self.assertEqual(bad_upload.status_code, 400)

        # 3. Start interview
        with patch(
            "backend.services.question_service.generate_questions",
            return_value=[{"question": "What is FastAPI?", "topic": "FastAPI", "difficulty": "beginner"}],
        ):
            start_resp = self.client.post(
                f"/interviews/{interview_id}/start",
                params={"topic": "FastAPI"},
            )
        self.assertEqual(start_resp.status_code, 200)
        q1_id = start_resp.json()["question_id"]

        # Starting again yields 409 Conflict
        dup_start = self.client.post(
            f"/interviews/{interview_id}/start",
            params={"topic": "FastAPI"},
        )
        self.assertEqual(dup_start.status_code, 409)

        # 4. Submit answer when BOTH AI evaluation and question gen are unavailable -> answer stays saved
        with (
            patch(
                "backend.services.evaluation_service.evaluate_answer",
                side_effect=AIServiceUnavailableError(),
            ),
            patch(
                "backend.services.question_service.generate_questions",
                side_effect=AIServiceUnavailableError(),
            ),
        ):
            fail_submit = self.client.post(
                f"/interviews/{interview_id}/submit-answer",
                json={"question_id": q1_id, "answer_text": "FastAPI is an async Python web framework."},
            )
        self.assertEqual(fail_submit.status_code, 200)
        self.assertEqual(fail_submit.json()["status"], "saved_pending_evaluation")

        state_resp = self.client.get(f"/interviews/{interview_id}/state")
        self.assertEqual(state_resp.json()["status"], "pending_evaluation")
        self.assertEqual(state_resp.json()["bot_name"], "Altron")

        # 5. Resume recovers evaluation AND generates Q2
        with (
            patch(
                "backend.services.evaluation_service.evaluate_answer",
                return_value={
                    "score": 88.0,
                    "knowledge_level": "intermediate",
                    "confidence": "high",
                    "missing_concepts": "none",
                    "feedback": "Accurate and concise.",
                    "next_difficulty": "intermediate",
                },
            ),
            patch(
                "backend.services.question_service.generate_questions",
                return_value=[
                    {
                        "question": "How does FastAPI validate request payloads?",
                        "topic": "FastAPI",
                        "difficulty": "intermediate",
                    }
                ],
            ),
        ):
            resume_resp = self.client.post(f"/interviews/{interview_id}/resume")
        self.assertEqual(resume_resp.status_code, 200)
        resume_data = resume_resp.json()
        self.assertEqual(resume_data["status"], "awaiting_answer")
        q2_id = resume_data["current_question"]["question_id"]

        # 6. Submit final answer -> interview complete
        with patch(
            "backend.services.evaluation_service.evaluate_answer",
            return_value={
                "score": 92.0,
                "knowledge_level": "advanced",
                "confidence": "high",
                "missing_concepts": "none",
                "feedback": "Explained Pydantic models clearly.",
                "next_difficulty": "advanced",
            },
        ):
            final_submit = self.client.post(
                f"/interviews/{interview_id}/submit-answer",
                json={"question_id": q2_id, "answer_text": "It uses Pydantic v2 schemas and type annotations."},
            )
        self.assertEqual(final_submit.status_code, 200)
        self.assertTrue(final_submit.json()["interview_complete"])

        # 7. Reports
        cand_report = self.client.get(f"/interviews/{interview_id}/report/candidate")
        self.assertEqual(cand_report.status_code, 200)
        self.assertTrue(cand_report.json()["report_complete"])
        self.assertEqual(cand_report.json()["overall_score"], 90.0)

        qual_report = self.client.get(f"/interviews/{interview_id}/report/quality")
        self.assertEqual(qual_report.status_code, 200)
        self.assertTrue(qual_report.json()["adaptive_behavior_detected"])

    def test_evaluation_failure_stores_answer_and_advances_to_next_question(self) -> None:
        create_resp = self.client.post(
            "/interviews/",
            json={
                "title": "Data Engineer",
                "role": "Data Engineer",
                "experience_level": "Junior",
                "duration_minutes": 20,
                "total_questions": 2,
            },
        )
        self.assertEqual(create_resp.status_code, 201)
        interview_id = create_resp.json()["interview_id"]

        with patch(
            "backend.services.question_service.generate_questions",
            return_value=[{"question": "What is ETL?", "topic": "ETL", "difficulty": "beginner"}],
        ):
            start_resp = self.client.post(f"/interviews/{interview_id}/start", params={"topic": "ETL"})
        self.assertEqual(start_resp.status_code, 200)
        q1_id = start_resp.json()["question_id"]

        # Evaluation breaks, but next question generation succeeds
        with (
            patch(
                "backend.services.evaluation_service.evaluate_answer",
                side_effect=AIServiceUnavailableError(),
            ),
            patch(
                "backend.services.question_service.generate_questions",
                return_value=[
                    {
                        "question": "How do you handle schema drift in pipelines?",
                        "topic": "ETL",
                        "difficulty": "beginner",
                    }
                ],
            ),
        ):
            submit_resp = self.client.post(
                f"/interviews/{interview_id}/submit-answer",
                json={"question_id": q1_id, "answer_text": "Extract, transform, load data."},
            )

        self.assertEqual(submit_resp.status_code, 200)
        data = submit_resp.json()
        self.assertEqual(data["status"], "saved_pending_evaluation_continued")
        self.assertIsNone(data["evaluation"])
        self.assertFalse(data["interview_complete"])
        self.assertIsNotNone(data["next_question"])
        self.assertEqual(data["next_question"]["question_order"], 2)
        self.assertEqual(
            data["next_question"]["question_text"],
            "How do you handle schema drift in pipelines?",
        )

        # State should show Q1 answered (evaluation pending) and Q2 awaiting answer
        state_resp = self.client.get(f"/interviews/{interview_id}/state")
        self.assertEqual(state_resp.status_code, 200)
        state = state_resp.json()
        self.assertEqual(state["status"], "awaiting_answer")
        self.assertEqual(len(state["history"]), 1)
        self.assertEqual(state["history"][0]["answer"], "Extract, transform, load data.")
        self.assertIsNone(state["history"][0]["evaluation"])
        self.assertEqual(state["current_question"]["question_order"], 2)

        # Answer Q2 normally, then resume recovers Q1's missing evaluation
        q2_id = state["current_question"]["question_id"]
        with patch(
            "backend.services.evaluation_service.evaluate_answer",
            return_value={
                "score": 82.0,
                "knowledge_level": "intermediate",
                "confidence": "high",
                "missing_concepts": "none",
                "feedback": "Good explanation.",
                "next_difficulty": "intermediate",
            },
        ):
            q2_submit = self.client.post(
                f"/interviews/{interview_id}/submit-answer",
                json={"question_id": q2_id, "answer_text": "Use schema registries and validation."},
            )
        self.assertEqual(q2_submit.status_code, 200)

        # State recognizes Q1 evaluation is still pending
        mid_state = self.client.get(f"/interviews/{interview_id}/state").json()
        self.assertEqual(mid_state["status"], "pending_evaluation")

        with patch(
            "backend.services.evaluation_service.evaluate_answer",
            return_value={
                "score": 76.0,
                "knowledge_level": "beginner",
                "confidence": "medium",
                "missing_concepts": "staging",
                "feedback": "Accurate overview.",
                "next_difficulty": "beginner",
            },
        ):
            resumed = self.client.post(f"/interviews/{interview_id}/resume").json()

        self.assertEqual(resumed["status"], "complete")
        self.assertIsNotNone(resumed["history"][0]["evaluation"])
        self.assertEqual(resumed["history"][0]["evaluation"]["score"], 76.0)

    def test_different_interview_ids_avoid_repeating_same_questions(self) -> None:
        payload = {
            "title": "Data Analyst",
            "role": "Data Analyst",
            "experience_level": "Fresher",
            "duration_minutes": 30,
            "total_questions": 2,
        }
        id1 = self.client.post("/interviews/", json=payload).json()["interview_id"]
        id2 = self.client.post("/interviews/", json=payload).json()["interview_id"]

        with (
            patch("backend.services.vector_store.query_knowledge_base", return_value=["PCA context"]),
            patch(
                "backend.services.llm_client.call_llm",
                return_value='[{"question": "What is PCA?", "topic": "PCA", "difficulty": "beginner"}]',
            ),
        ):
            q1_student1 = self.client.post(
                f"/interviews/{id1}/start", params={"topic": "PCA"}
            ).json()
        self.assertEqual(q1_student1["question_text"], "What is PCA?")

        # Even if LLM proposes Student 1's question first, Student 2 gets the distinct alternative.
        with (
            patch("backend.services.vector_store.query_knowledge_base", return_value=["PCA context"]),
            patch(
                "backend.services.llm_client.call_llm",
                return_value=(
                    '['
                    '{"question": "What is PCA?", "topic": "PCA", "difficulty": "beginner"}, '
                    '{"question": "Why do we scale features before applying PCA?", "topic": "PCA", "difficulty": "beginner"}'
                    ']'
                ),
            ),
        ):
            q1_student2 = self.client.post(
                f"/interviews/{id2}/start", params={"topic": "PCA"}
            ).json()

        self.assertEqual(
            q1_student2["question_text"],
            "Why do we scale features before applying PCA?",
        )
        self.assertNotEqual(q1_student1["question_text"], q1_student2["question_text"])

    @patch("backend.services.llm_client.time.sleep", return_value=None)
    def test_mid_session_bedrock_fallback_preserves_history_and_recovers(
        self, _mock_sleep: MagicMock
    ) -> None:
        class _BedrockErr(Exception):
            def __init__(self, code: str, status: int) -> None:
                super().__init__(code)
                self.response = {
                    "Error": {"Code": code, "Message": code},
                    "ResponseMetadata": {"HTTPStatusCode": status},
                }

        def _bedrock_msg(text: str) -> dict:
            return {"output": {"message": {"content": [{"text": text}]}}}

        mock_bedrock = MagicMock()
        # 1. Start Q1 succeeds on primary
        # 2. Submit Q1 eval: primary hits 429 -> fallback evaluates Q1 (score 88)
        # 3. Submit Q1 next_question: skipped primary due to cooldown -> fallback generates Q2
        # 4. Submit Q2 eval: fallback hits 503 x2, primary (cooldown-last-resort) hits 429 -> all fail
        # 5. Resume Q2: fallback recovers and completes evaluation
        mock_bedrock.converse.side_effect = [
            _bedrock_msg('[{"question": "What is PCA?", "topic": "PCA", "difficulty": "beginner"}]'),
            _BedrockErr("ThrottlingException", 429),
            _bedrock_msg(
                '{"score": 88, "knowledge_level": "intermediate", "confidence": "high", '
                '"missing_concepts": "none", "feedback": "Clear explanation.", "next_difficulty": "intermediate"}'
            ),
            _bedrock_msg(
                '[{"question": "How does feature scaling impact PCA?", "topic": "PCA", "difficulty": "intermediate"}]'
            ),
            _BedrockErr("ServiceUnavailableException", 503),
            _BedrockErr("ServiceUnavailableException", 503),
            _BedrockErr("ThrottlingException", 429),
            _bedrock_msg(
                '{"score": 91, "knowledge_level": "advanced", "confidence": "high", '
                '"missing_concepts": "none", "feedback": "Great answer.", "next_difficulty": "advanced"}'
            ),
        ]

        with (
            patch("backend.services.vector_store.query_knowledge_base", return_value=["PCA context"]),
            patch("backend.services.llm_client.get_bedrock_client", return_value=mock_bedrock),
            patch.object(settings, "LLM_PROVIDER", "bedrock"),
            patch.object(settings, "BEDROCK_MODEL_ID", "model-primary"),
            patch.object(settings, "BEDROCK_FALLBACK_MODELS", ["model-fallback"]),
            patch.object(settings, "LLM_MAX_RETRIES", 2),
            patch.object(settings, "LLM_MODEL_COOLDOWN_SECONDS", 60),
        ):
            iid = self.client.post(
                "/interviews/",
                json={
                    "title": "ML Interview",
                    "role": "ML Engineer",
                    "experience_level": "Mid",
                    "duration_minutes": 30,
                    "total_questions": 2,
                },
            ).json()["interview_id"]

            q1 = self.client.post(f"/interviews/{iid}/start", params={"topic": "PCA"}).json()
            self.assertEqual(q1["question_text"], "What is PCA?")

            # Submit Q1: primary throttles, fallback evaluates and generates Q2
            sub1 = self.client.post(
                f"/interviews/{iid}/submit-answer",
                json={"question_id": q1["question_id"], "answer_text": "Dimensionality reduction."},
            ).json()
            self.assertEqual(sub1["status"], "ok")
            self.assertEqual(sub1["evaluation"]["score"], 88.0)
            self.assertEqual(sub1["next_question"]["difficulty"], "intermediate")

            # Verify Q2 prompt received Q1 in avoid list and score context even after model switch
            q2_prompt = mock_bedrock.converse.call_args_list[3].kwargs["messages"][0]["content"][0]["text"]
            self.assertIn("What is PCA?", q2_prompt)
            self.assertIn("88.0/100", q2_prompt)

            # Submit Q2: all models fail -> answer preserved, graceful pending state
            sub2 = self.client.post(
                f"/interviews/{iid}/submit-answer",
                json={"question_id": sub1["next_question"]["question_id"], "answer_text": "Scaling prevents large-magnitude features from dominating."},
            ).json()
            self.assertEqual(sub2["status"], "saved_pending_evaluation")

            state_before_resume = self.client.get(f"/interviews/{iid}/state").json()
            self.assertEqual(state_before_resume["status"], "pending_evaluation")
            self.assertEqual(len(state_before_resume["history"]), 2)
            self.assertIsNone(state_before_resume["history"][1]["evaluation"])

            # Resume completes evaluation cleanly
            resumed = self.client.post(f"/interviews/{iid}/resume").json()
            self.assertEqual(resumed["status"], "complete")
            self.assertEqual(resumed["history"][1]["evaluation"]["score"], 91.0)


if __name__ == "__main__":
    unittest.main()
