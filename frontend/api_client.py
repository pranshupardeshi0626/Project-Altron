from typing import Any
import requests

try:
    from frontend.config import BACKEND_URL, REQUEST_TIMEOUT
except ModuleNotFoundError:
    from config import BACKEND_URL, REQUEST_TIMEOUT


class BackendClient:
    """Thin HTTP client wrapping Adaptive AI Interview Platform backend API calls."""

    def __init__(self, base_url: str = BACKEND_URL, timeout: int = REQUEST_TIMEOUT) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def request(self, method: str, path: str, **kwargs: Any) -> requests.Response | None:
        try:
            return requests.request(
                method,
                f"{self.base_url}{path}",
                timeout=self.timeout,
                **kwargs,
            )
        except requests.exceptions.RequestException:
            return None

    def create_interview(self, payload: dict[str, Any]) -> requests.Response | None:
        return self.request("POST", "/interviews/", json=payload)

    def get_interview(self, interview_id: int) -> requests.Response | None:
        return self.request("GET", f"/interviews/{interview_id}")

    def list_interviews(self, limit: int = 20) -> requests.Response | None:
        return self.request("GET", "/interviews/", params={"limit": limit})

    def upload_documents(
        self,
        interview_id: int,
        jd_file: tuple[str, bytes] | None = None,
        syllabus_file: tuple[str, bytes] | None = None,
    ) -> requests.Response | None:
        files: dict[str, tuple[str, bytes]] = {}
        if jd_file is not None:
            files["jd_file"] = jd_file
        if syllabus_file is not None:
            files["syllabus_file"] = syllabus_file
        return self.request("POST", f"/interviews/{interview_id}/upload", files=files)

    def start_interview(self, interview_id: int, topic: str) -> requests.Response | None:
        return self.request("POST", f"/interviews/{interview_id}/start", params={"topic": topic})

    def submit_answer(
        self,
        interview_id: int,
        question_id: int,
        answer_text: str,
        time_taken_seconds: int | None = None,
    ) -> requests.Response | None:
        payload: dict[str, Any] = {
            "question_id": question_id,
            "answer_text": answer_text,
        }
        if time_taken_seconds is not None:
            payload["time_taken_seconds"] = time_taken_seconds
        return self.request(
            "POST",
            f"/interviews/{interview_id}/submit-answer",
            json=payload,
        )

    def resume_interview(self, interview_id: int) -> requests.Response | None:
        return self.request("POST", f"/interviews/{interview_id}/resume")

    def get_state(self, interview_id: int) -> requests.Response | None:
        return self.request("GET", f"/interviews/{interview_id}/state")

    def get_candidate_report(self, interview_id: int) -> requests.Response | None:
        return self.request("GET", f"/interviews/{interview_id}/report/candidate")

    def get_quality_report(self, interview_id: int) -> requests.Response | None:
        return self.request("GET", f"/interviews/{interview_id}/report/quality")
