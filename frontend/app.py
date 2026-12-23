import html
import time

import streamlit as st

try:
    from frontend.api_client import BackendClient
    from frontend.config import BOT_NAME
except ModuleNotFoundError:
    from api_client import BackendClient
    from config import BOT_NAME

client = BackendClient()

st.set_page_config(
    page_title=f"Adaptive AI Interview Platform | {BOT_NAME}",
    page_icon="🤖",
    layout="wide",
)

# ---------- Subtle theme-safe styling ----------
st.markdown(
    """
    <style>
    .block-container { max-width: 960px; padding-top: 1.5rem; padding-bottom: 3rem; }
    .altron-hero {
        padding: 1.25rem 1.5rem;
        border-radius: 14px;
        border: 1px solid rgba(128, 128, 128, 0.25);
        background: linear-gradient(135deg, rgba(59, 130, 246, 0.10), rgba(16, 185, 129, 0.08));
        margin-bottom: 1rem;
    }
    .altron-hero h1 { margin: 0 0 0.25rem 0; font-size: 1.75rem; }
    .altron-hero p { margin: 0; opacity: 0.85; font-size: 0.98rem; }
    .altron-card {
        padding: 0.9rem 1.1rem;
        border-radius: 12px;
        border: 1px solid rgba(128, 128, 128, 0.22);
        background: rgba(128, 128, 128, 0.05);
        margin-bottom: 0.75rem;
    }
    .diff-pill {
        display: inline-block;
        padding: 0.15rem 0.6rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.03em;
    }
    .diff-beginner { background: rgba(16, 185, 129, 0.16); color: #10b981; border: 1px solid rgba(16, 185, 129, 0.35); }
    .diff-intermediate { background: rgba(245, 158, 11, 0.16); color: #f59e0b; border: 1px solid rgba(245, 158, 11, 0.35); }
    .diff-advanced { background: rgba(239, 68, 68, 0.16); color: #ef4444; border: 1px solid rgba(239, 68, 68, 0.35); }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------- Session state ----------
DEFAULTS = {
    "candidate_name": "",
    "interview_id": None,
    "interview_meta": None,
    "docs_uploaded": False,
    "current_question": None,
    "history": [],
    "total_questions": 3,
    "interview_complete": False,
    "needs_resume": False,
    "unsent_answer": None,
    "notice": None,
    "question_started_at": None,
    "last_tracked_question_id": None,
    "candidate_report": None,
    "quality_report": None,
}
for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


def difficulty_badge(level: str | None) -> str:
    lvl = (level or "beginner").lower()
    css_cls = {
        "beginner": "diff-beginner",
        "intermediate": "diff-intermediate",
        "advanced": "diff-advanced",
    }.get(lvl, "diff-beginner")
    return f'<span class="diff-pill {css_cls}">{html.escape(lvl)}</span>'


def api_error(resp) -> None:
    if resp is None:
        st.error("Cannot reach the backend API. Make sure the FastAPI server is running.")
        return
    try:
        detail = resp.json().get("detail", resp.text)
    except Exception:
        detail = resp.text
    st.error(f"Request failed ({resp.status_code}): {detail}")


def fetch_interview_meta(interview_id: int) -> None:
    resp = client.get_interview(interview_id)
    if resp is not None and resp.status_code == 200:
        meta = resp.json()
        st.session_state.interview_meta = meta
        st.session_state.total_questions = meta.get("total_questions", 3)
        st.session_state.docs_uploaded = bool(
            meta.get("jd_file_path") or meta.get("syllabus_file_path")
        )


def sync_question_timer(current_q: dict | None) -> None:
    qid = current_q.get("question_id") if current_q else None
    if qid != st.session_state.last_tracked_question_id:
        st.session_state.last_tracked_question_id = qid
        st.session_state.question_started_at = time.time() if qid is not None else None


def apply_state(state: dict) -> None:
    """Sync interview state from backend response into Streamlit session state."""
    st.session_state.interview_id = state["interview_id"]
    st.session_state.history = state["history"]
    st.session_state.current_question = state["current_question"]
    st.session_state.total_questions = state.get(
        "total_questions", st.session_state.total_questions
    )
    status = state["status"]
    st.session_state.interview_complete = status == "complete"
    st.session_state.needs_resume = status in ("pending_evaluation", "needs_next_question")
    st.session_state.unsent_answer = None
    st.session_state.candidate_report = None
    st.session_state.quality_report = None
    sync_question_timer(st.session_state.current_question)


def resume_interview(interview_id: int) -> bool:
    with st.spinner(f"Reconnecting with {BOT_NAME} and restoring your session..."):
        resp = client.resume_interview(interview_id)
    if resp is not None and resp.status_code == 200:
        fetch_interview_meta(interview_id)
        apply_state(resp.json())
        st.session_state.notice = None
        return True
    api_error(resp)
    return False


def send_answer(question_id: int, answer_text: str) -> None:
    """Submit an answer. The backend persists it before invoking Altron's evaluation."""
    interview_id = st.session_state.interview_id
    elapsed = None
    if st.session_state.question_started_at is not None:
        elapsed = max(0, int(time.time() - st.session_state.question_started_at))

    with st.spinner(f"{BOT_NAME} is reviewing your answer and preparing the next step..."):
        resp = client.submit_answer(
            interview_id,
            question_id,
            answer_text,
            time_taken_seconds=elapsed,
        )

    if resp is None or resp.status_code != 200:
        st.session_state.unsent_answer = {"question_id": question_id, "answer_text": answer_text}
        if resp is None:
            st.session_state.notice = "Could not reach the server. Your answer is kept safely on this page."
        else:
            st.session_state.notice = (
                f"The server returned an error ({resp.status_code}). Your answer is kept safely on this page."
            )
        return

    result = resp.json()
    state_resp = client.get_state(interview_id)
    if state_resp is not None and state_resp.status_code == 200:
        apply_state(state_resp.json())
    else:
        st.session_state.needs_resume = True
        st.session_state.unsent_answer = None

    if result.get("status") == "ok":
        st.session_state.notice = None
    else:
        st.session_state.notice = result.get("message")


def build_greeting_text() -> str:
    meta = st.session_state.interview_meta or {}
    name = st.session_state.candidate_name.strip()
    salutation = f"Hello **{name}**!" if name else "Hello!"
    role_name = meta.get("role", "this role")
    exp = meta.get("experience_level", "")
    role_phrase = f"**{role_name}** ({exp})" if exp else f"**{role_name}**"
    total_q = meta.get("total_questions", st.session_state.total_questions)
    duration = meta.get("duration_minutes", 30)
    rag_note = (
        " I've reviewed your uploaded job description and syllabus, so my questions are tailored specifically to those materials."
        if st.session_state.docs_uploaded
        else " Upload a job description or syllabus in the sidebar if you'd like me to tailor questions to specific materials."
    )
    return (
        f"{salutation} Welcome to the **Adaptive AI Interview Platform**. "
        f"I'm **{BOT_NAME}**, your AI interviewer and evaluator for {role_phrase}.\n\n"
        f"Here is how today's session works:\n"
        f"- **Questions:** {total_q} adaptive questions (~{duration} minutes)\n"
        f"- **Real-time adaptation:** Strong answers raise the difficulty; if a topic feels unfamiliar, I'll adjust and explore other areas.{rag_note}\n\n"
        f"Take your time, explain your reasoning clearly, and let's begin!"
    )


# ---------- Top Banner ----------
st.markdown(
    f"""
    <div class="altron-hero">
        <h1>Adaptive AI Interview Platform</h1>
        <p>Conducted by <strong>{html.escape(BOT_NAME)}</strong> &mdash; Role-specific RAG questions, real-time difficulty adaptation &amp; structured evaluations</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------- Sidebar ----------
with st.sidebar:
    st.subheader("Candidate & Session Setup")
    st.session_state.candidate_name = st.text_input(
        "Your Name (optional)",
        value=st.session_state.candidate_name,
        placeholder="e.g. Alex",
    )

    step1_done = st.session_state.interview_id is not None
    step2_done = st.session_state.docs_uploaded
    step3_done = bool(st.session_state.current_question or st.session_state.history or st.session_state.interview_complete)

    with st.expander(f"{'✅' if step1_done else '1️⃣'} Step 1: Create Interview", expanded=not step1_done):
        title = st.text_input("Interview Title", "Data Analyst Interview")
        role = st.text_input("Target Role", "Data Analyst")
        experience_level = st.selectbox("Experience Level", ["Fresher", "Junior", "Mid", "Senior"])
        duration_minutes = st.number_input("Duration (minutes)", min_value=5, max_value=180, value=30)
        total_questions = st.number_input("Number of Questions", min_value=1, max_value=15, value=3)

        if st.button("Create Interview Session", use_container_width=True, type="primary"):
            resp = client.create_interview(
                {
                    "title": title,
                    "role": role,
                    "experience_level": experience_level,
                    "duration_minutes": int(duration_minutes),
                    "total_questions": int(total_questions),
                }
            )
            if resp is not None and resp.status_code in (200, 201):
                meta = resp.json()
                st.session_state.interview_id = meta["interview_id"]
                st.session_state.interview_meta = meta
                st.session_state.docs_uploaded = False
                st.session_state.total_questions = meta["total_questions"]
                st.session_state.current_question = None
                st.session_state.history = []
                st.session_state.interview_complete = False
                st.session_state.needs_resume = False
                st.session_state.unsent_answer = None
                st.session_state.notice = None
                st.session_state.candidate_report = None
                st.session_state.quality_report = None
                sync_question_timer(None)
                st.success(f"Session #{meta['interview_id']} ready!")
                st.rerun()
            else:
                api_error(resp)

    with st.expander(
        f"{'✅' if step2_done else '2️⃣'} Step 2: Upload JD / Syllabus",
        expanded=step1_done and not step3_done,
    ):
        jd_file = st.file_uploader("Job Description (PDF, DOCX, TXT)", type=["pdf", "docx", "txt"])
        syllabus_file = st.file_uploader("Syllabus / Study Guide (optional)", type=["pdf", "docx", "txt"])
        if st.button("Upload & Index for RAG", use_container_width=True):
            if not st.session_state.interview_id:
                st.warning("Create an interview first.")
            elif not jd_file and not syllabus_file:
                st.warning("Choose at least one file first.")
            else:
                with st.spinner("Extracting and indexing document chunks..."):
                    resp = client.upload_documents(
                        st.session_state.interview_id,
                        jd_file=(jd_file.name, jd_file.getvalue()) if jd_file else None,
                        syllabus_file=(syllabus_file.name, syllabus_file.getvalue())
                        if syllabus_file
                        else None,
                    )
                if resp is not None and resp.status_code == 200:
                    data = resp.json()
                    st.session_state.interview_meta = data.get("interview", st.session_state.interview_meta)
                    st.session_state.docs_uploaded = True
                    st.success(
                        f"Indexed! JD chunks: {data['jd_chunks_stored']}, "
                        f"Syllabus chunks: {data['syllabus_chunks_stored']}"
                    )
                else:
                    api_error(resp)

    with st.expander(
        f"{'✅' if step3_done else '3️⃣'} Step 3: Start with {BOT_NAME}",
        expanded=step1_done and not step3_done,
    ):
        topic = st.text_input("Starting Topic", "PCA")
        if st.button(f"Start Interview with {BOT_NAME}", use_container_width=True, type="primary"):
            if not st.session_state.interview_id:
                st.warning("Create an interview first.")
            else:
                with st.spinner(f"{BOT_NAME} is preparing your opening question..."):
                    resp = client.start_interview(st.session_state.interview_id, topic)
                if resp is not None and resp.status_code == 200:
                    st.session_state.current_question = resp.json()
                    st.session_state.history = []
                    st.session_state.interview_complete = False
                    st.session_state.needs_resume = False
                    st.session_state.unsent_answer = None
                    st.session_state.notice = None
                    st.session_state.candidate_report = None
                    st.session_state.quality_report = None
                    sync_question_timer(st.session_state.current_question)
                    st.rerun()
                else:
                    api_error(resp)

    st.divider()
    st.subheader("Resume Existing Session")
    resume_id = st.number_input("Interview ID", min_value=1, step=1, value=1)
    if st.button("Resume Interview", use_container_width=True):
        if resume_interview(int(resume_id)):
            st.rerun()

# ---------- Lobby View (Before Interview Created) ----------
if st.session_state.interview_id is None:
    with st.chat_message("assistant", avatar="🤖"):
        name = st.session_state.candidate_name.strip()
        greeting_name = f" **{name}**" if name else ""
        st.markdown(
            f"Hi{greeting_name}! I'm **{BOT_NAME}**, your adaptive AI technical interviewer.\n\n"
            "To begin:\n"
            "1. **Create an Interview** in the sidebar with your target role and question count.\n"
            "2. **Upload a Job Description or Syllabus** (optional) so I can ground questions in your material.\n"
            "3. Click **Start Interview** and we'll begin right here in chat.\n\n"
            "*Already have an Interview ID? Enter it under **Resume Existing Session** in the sidebar.*"
        )

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            '<div class="altron-card"><strong>1. Role-Specific RAG</strong><br/>Questions grounded in your JD &amp; syllabus.</div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            '<div class="altron-card"><strong>2. Real-Time Adaptation</strong><br/>Difficulty scales dynamically with every answer.</div>',
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            '<div class="altron-card"><strong>3. Crash-Safe Recovery</strong><br/>Every answer is persisted before evaluation.</div>',
            unsafe_allow_html=True,
        )
    st.stop()

# ---------- Active Interview Room ----------
meta = st.session_state.interview_meta or {}
answered_count = len(st.session_state.history)
total_q = max(1, int(meta.get("total_questions", st.session_state.total_questions or 1)))
active_q = st.session_state.current_question
current_difficulty = (
    active_q.get("difficulty")
    if active_q
    else (st.session_state.history[-1].get("difficulty") if st.session_state.history else "beginner")
)

progress_val = min(1.0, answered_count / total_q)
m1, m2, m3, m4 = st.columns([1.4, 1.2, 1.0, 1.2])
with m1:
    st.metric("Role", meta.get("role", "Technical Role"))
with m2:
    st.metric("Progress", f"{answered_count} / {total_q} answered")
with m3:
    st.metric("Session ID", f"#{st.session_state.interview_id}")
with m4:
    st.markdown("**Current Level**")
    st.markdown(difficulty_badge(current_difficulty), unsafe_allow_html=True)

st.progress(progress_val)

# Altron's Greeting at the start of the interview room
with st.chat_message("assistant", avatar="🤖"):
    st.markdown(build_greeting_text())

# Conversation History
for idx, item in enumerate(st.session_state.history, start=1):
    with st.chat_message("assistant", avatar="🤖"):
        st.markdown(
            f"**{BOT_NAME}** &middot; Question {idx} of {total_q} &nbsp; "
            f"{difficulty_badge(item.get('difficulty'))}",
            unsafe_allow_html=True,
        )
        st.write(item["question"])

    with st.chat_message("user", avatar="👤"):
        st.write(item["answer"])

    ev = item.get("evaluation")
    if ev:
        score = ev.get("score")
        score_label = f"{score:.0f}/100" if isinstance(score, (int, float)) else "-"
        with st.expander(f"See {BOT_NAME}'s evaluation — Score: {score_label}"):
            if isinstance(score, (int, float)):
                st.progress(max(0.0, min(1.0, score / 100.0)))
            ec1, ec2, ec3 = st.columns(3)
            ec1.metric("Score", score_label)
            ec2.metric("Knowledge Level", str(ev.get("knowledge_level") or "-").title())
            ec3.metric("Confidence", str(ev.get("confidence") or "-").title())
            st.write(f"**Feedback:** {ev.get('feedback') or '-'}")
            st.write(f"**Missing concepts:** {ev.get('missing_concepts') or 'none'}")
    else:
        st.info(f"Your answer is saved. {BOT_NAME}'s evaluation is queued for recovery.")

if st.session_state.notice:
    st.warning(st.session_state.notice)

# Active Step / Prompt
if st.session_state.unsent_answer:
    st.warning("Your last answer was not confirmed by the server.")
    st.code(st.session_state.unsent_answer["answer_text"])
    if st.button("Retry Sending Answer", type="primary"):
        pending = st.session_state.unsent_answer
        st.session_state.unsent_answer = None
        send_answer(pending["question_id"], pending["answer_text"])
        st.rerun()

elif st.session_state.needs_resume:
    st.warning(
        f"{BOT_NAME} encountered a temporary delay on the last step. "
        "Your answer is safely stored — click Resume to finish it."
    )
    if st.button(f"Resume with {BOT_NAME}", type="primary"):
        if resume_interview(st.session_state.interview_id):
            st.rerun()

elif st.session_state.interview_complete:
    with st.chat_message("assistant", avatar="🤖"):
        name = st.session_state.candidate_name.strip()
        closing_name = f", **{name}**" if name else ""
        st.success(
            f"Great job{closing_name}! We've completed all {total_q} questions. "
            f"Open the **Reports** section below to review {BOT_NAME}'s assessment."
        )

elif st.session_state.current_question:
    q = st.session_state.current_question
    q_num = q.get("question_order", answered_count + 1)
    topic_label = q.get("topic") or "General"
    with st.chat_message("assistant", avatar="🤖"):
        st.markdown(
            f"**{BOT_NAME}** &middot; Question {q_num} of {total_q} &middot; "
            f"**{html.escape(str(topic_label))}** &nbsp; {difficulty_badge(q.get('difficulty'))}",
            unsafe_allow_html=True,
        )
        st.write(q["question_text"])

    answer = st.chat_input(f"Type your answer for {BOT_NAME}...")
    if answer:
        send_answer(q["question_id"], answer)
        st.rerun()

else:
    st.info(f"Pick a starting topic in the sidebar and click **Start Interview with {BOT_NAME}**.")

# ---------- Reports ----------
if st.session_state.history:
    st.divider()
    st.subheader(f"{BOT_NAME}'s Interview Reports")

    tab_cand, tab_qual = st.tabs(["📊 Candidate Performance Report", "🧪 Interview Quality Report"])

    with tab_cand:
        if st.button("Generate / Refresh Candidate Report", key="btn_cand_report"):
            with st.spinner(f"{BOT_NAME} is compiling the candidate performance report..."):
                resp = client.get_candidate_report(st.session_state.interview_id)
            if resp is not None and resp.status_code == 200:
                st.session_state.candidate_report = resp.json()
            else:
                api_error(resp)

        r = st.session_state.candidate_report
        if r:
            if not r["report_complete"]:
                st.warning(
                    f"Partial report: {r['questions_asked']} of {r['total_questions_planned']} "
                    f"questions asked, {r['questions_pending_evaluation']} pending evaluation."
                )
            rc1, rc2, rc3 = st.columns(3)
            rc1.metric("Overall Score", f"{r['overall_score']}/100")
            rc2.metric(
                "Evaluated",
                f"{r['questions_evaluated']} / {r['total_questions_planned']}",
            )
            rc3.metric("Highest Difficulty", str(r["highest_difficulty_reached"]).title())

            if r.get("topic_breakdown"):
                st.markdown("**Topic Breakdown**")
                for t_name, t_score in r["topic_breakdown"].items():
                    st.write(f"{t_name}: **{t_score}/100**")
                    st.progress(max(0.0, min(1.0, float(t_score) / 100.0)))

            sc1, sc2 = st.columns(2)
            with sc1:
                st.markdown("**Strengths**")
                st.write(", ".join(r["strengths"]) or "None identified yet")
            with sc2:
                st.markdown("**Areas to Improve**")
                st.write(", ".join(r["weaknesses"]) or "None")

            if r["recommended_focus_areas"]:
                st.markdown("**Recommended Focus Areas**")
                for area in r["recommended_focus_areas"]:
                    st.write(f"- {area}")

            st.markdown("**Question Timeline**")
            for t in r["timeline"]:
                score = f"{t['score']}/100" if t["score"] is not None else "-"
                st.markdown(
                    f"- **Q{t['question_order']}** [{t['difficulty']}] — Score: **{score}** (`{t['status']}`)"
                )

    with tab_qual:
        if st.button("Generate / Refresh Quality Report", key="btn_qual_report"):
            with st.spinner("Analyzing interview quality metrics..."):
                resp = client.get_quality_report(st.session_state.interview_id)
            if resp is not None and resp.status_code == 200:
                st.session_state.quality_report = resp.json()
            else:
                api_error(resp)

        qr = st.session_state.quality_report
        if qr:
            qc1, qc2, qc3 = st.columns(3)
            qc1.metric("Questions Asked", qr["total_questions_asked"])
            qc2.metric("Repeated Questions", qr["repeated_questions"])
            qc3.metric("Adaptive Difficulty", "Yes" if qr["adaptive_behavior_detected"] else "No")
            st.write(f"**Topics covered:** {', '.join(qr['topics_covered']) or '-'}")
            st.markdown("**Difficulty Distribution (%)**")
            st.json(qr["difficulty_distribution"])
