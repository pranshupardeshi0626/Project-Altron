<div align="center">

# Adaptive AI Interview Platform

### Powered by **Altron** — Your Adaptive AI Interviewer & Evaluator

**Upload a job description. Let Altron run a role-specific interview that adapts to every answer.**

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-4169E1?logo=postgresql&logoColor=white)
![ChromaDB](https://img.shields.io/badge/ChromaDB-RAG-FF6F00)
![Gemini](https://img.shields.io/badge/Google%20Gemini-4285F4?logo=google&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)

</div>

---

## Why this exists

Technical interviews are slow to prepare, inconsistent between interviewers, and hard to scale. Most "AI interview" tools are generic chatbots.

The Adaptive AI Interview Platform reads **your** job description and syllabus, builds an isolated RAG knowledge base per interview, and lets **Altron** conduct an interview that **adapts difficulty in real time** based on candidate performance. Afterward, it produces both a candidate performance report and an interview quality report.

## Features

| Feature | Description |
|---|---|
| **Role-specific questions** | Altron generates questions grounded in your JD and syllabus via RAG instead of generic prompts. |
| **Adaptive difficulty** | Strong answers (`>= 80`) prompt Altron to raise difficulty; weak answers (`< 50`) lower it. |
| **Structured evaluation** | Altron scores each answer (`0-100`) with knowledge level, confidence, missing concepts, and written feedback. |
| **Crash-safe session recovery** | Answers are saved to PostgreSQL *before* calling Altron. If evaluation fails mid-interview, Altron keeps the answer for later evaluation and moves straight to the next question; interrupted steps also resume via `POST /interviews/{id}/resume`. |
| **Dual reporting** | Candidate performance report and interview quality report (repetition & difficulty distribution). |
| **Automatic model failover** | If one model fails or hits its rate/quota limit, Altron automatically shifts to the next available model in the fallback chain with cooldown tracking and transient backoff retries. |
| **Multi-format documents** | Safe upload validation and parsing for PDF, DOCX, and TXT files. |

## Automatic Model Failover

Altron is designed to keep interviews running even when a Gemini model fails or exhausts its quota:

- **Ordered model chain**: Requests try `GEMINI_MODEL`, then `GEMINI_FALLBACK_MODEL`, and then each model in `GEMINI_FALLBACK_MODELS` (`gemini-2.5-flash`, `gemini-2.5-flash-lite`, `gemini-2.0-flash` by default).
- **Instant shift on failure or limit**:
  - On **rate/quota limits (`429`)**, the exhausted model is placed in cooldown (`LLM_MODEL_COOLDOWN_SECONDS`) and Altron immediately shifts to the next healthy model (subsequent requests also start directly on the healthy model until cooldown expires).
  - On **unavailable models (`404`)**, the model is disabled for the running process and Altron shifts immediately.
  - On **transient server errors (`500`, `503`, `504`)** or unexpected failures, Altron retries briefly with backoff and then shifts automatically to the next model.
- **Uninterrupted evaluation fallback**: If evaluation still cannot complete, the candidate's answered question is saved in PostgreSQL for later recovery (`POST /interviews/{id}/resume` or Candidate Report), and Altron continues immediately to the next question.

## Architecture

```text
Adaptive AI Interview Platform/
├── backend/
│   ├── main.py                  # FastAPI app factory, lifespan, middleware, error handlers
│   ├── app.py                   # Backwards-compatible ASGI entrypoint
│   ├── core/                    # Settings (Pydantic), structured logging, domain exceptions
│   ├── db/                      # SQLAlchemy engine/session, ORM models, readiness check
│   ├── schemas/                 # Pydantic v2 request/response contracts
│   ├── repositories/            # Database queries with eager loading
│   ├── services/                # LLM client, document parser, vector store, session & reports
│   └── api/routes/              # Thin HTTP routers (/health, /interviews)
├── frontend/
│   ├── config.py                # Frontend environment settings
│   ├── api_client.py            # Backend HTTP client wrapper
│   ├── app.py                   # Streamlit UI (Altron interviewer & evaluator)
│   └── Dockerfile
├── tests/
│   ├── unit/                    # Service-level unit tests (LLM, docs, eval, reports, state)
│   └── integration/             # End-to-end FastAPI TestClient lifecycle tests
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
└── .env.example
```

## Quick start (Local)

**Requirements:** Python 3.11+, PostgreSQL, and a [Gemini API key](https://aistudio.google.com/apikey).

The backend and frontend use separate virtual environments to avoid package version conflicts.

### 1. Configure environment

```bash
cp .env.example .env
```

Update `DATABASE_URL` and `GEMINI_API_KEY` in `.env`. Create an empty PostgreSQL database named `adaptive_ai_interview_platform` (tables are created automatically on startup when `AUTO_CREATE_TABLES=true`).

### 2. Run the backend

```bash
python -m venv venv
venv\Scripts\activate          # macOS/Linux: source venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn backend.main:app --reload
```

- Interactive API docs: `http://127.0.0.1:8000/docs`
- Health / Readiness probes: `GET /health` and `GET /health/ready`

### 3. Run the frontend

In a second terminal:

```bash
python -m venv venv_frontend
venv_frontend\Scripts\activate  # macOS/Linux: source venv_frontend/bin/activate
python -m pip install -r frontend/requirements.txt
python -m streamlit run frontend/app.py
```

App URL: `http://localhost:8501`

## Quick start (Docker Compose)

```bash
cp .env.example .env
# Set GEMINI_API_KEY (or LLM_PROVIDER=bedrock + AWS credentials) in .env
docker compose up --build
```

## Deploying on AWS with Amazon Bedrock

Altron supports **Amazon Bedrock** natively via the Bedrock Runtime **Converse API** (`boto3`), with automatic multi-model failover across Bedrock foundation models (Amazon Nova, Anthropic Claude, Meta Llama).

1. **Enable Bedrock model access** in the AWS Bedrock console for your target region (e.g., `us-east-1`):
   - `us.amazon.nova-pro-v1:0` (primary)
   - `us.amazon.nova-lite-v1:0`, `us.anthropic.claude-3-5-haiku-20241022-v1:0`, `us.meta.llama3-3-70b-instruct-v1:0` (fallbacks)
2. **Attach IAM permissions** using [deploy/aws/iam-bedrock-policy.json](deploy/aws/iam-bedrock-policy.json) to your ECS Task Role or App Runner Instance Role (no static AWS keys needed in production).
3. **Configure environment** using [.env.bedrock.example](.env.bedrock.example) (`LLM_PROVIDER=bedrock`, `AWS_REGION`, `BEDROCK_MODEL_ID`, `BEDROCK_FALLBACK_MODELS`, and an Amazon RDS PostgreSQL `DATABASE_URL`).
4. **Deploy**:
   - **AWS App Runner (backend)**: configure using [deploy/aws/apprunner.yaml](deploy/aws/apprunner.yaml).
   - **AWS ECS Fargate (backend + frontend)**: push images built from [Dockerfile](Dockerfile) and [frontend/Dockerfile](frontend/Dockerfile) to Amazon ECR and deploy with [deploy/aws/ecs-task-definition.json](deploy/aws/ecs-task-definition.json).
   - Verify with `GET /health` (`"llm_provider": "bedrock"`) and `GET /health/ready` (`"database": "connected"`).

## Cloud Deployment (AWS)

The `adaptive-ai-interview-api` backend has been built, containerized, and verified in AWS using the following production-style setup:

- **Compute / Hosting:** Containerized FastAPI backend deployed on **AWS ECS Fargate** (Region: `ap-southeast-2`, Cluster: `altron-cluster`, Service: `altron-api-task-service`, Task/Container: `altron-api-task`), exposed on port `8000` (Swagger UI verified at `http://<PUBLIC_IP>:8000/docs`).
- **Database:** Originally attempted on **AWS Aurora PostgreSQL Serverless v2** (`database-1`), then migrated to **Neon PostgreSQL (Free Tier)** using `postgresql+psycopg2://...?sslmode=require&channel_binding=require`.
- **Secrets & Security:** Database connection URI stored in **AWS Secrets Manager** under `adaptive-ai-interview/database-url`. Runtime access to **Amazon Bedrock** requires `bedrock:InvokeModel` and `bedrock:InvokeModelWithResponseStream` on the ECS **Task Role** (separate from the ECS **Task Execution Role** used to pull images from ECR and read Secrets Manager).
- **AI Inference:** The FastAPI application runs on **ECS Fargate** and calls **Amazon Bedrock** over the Runtime API for question generation and answer evaluation (the app itself is hosted on ECS Fargate, *not* on Bedrock).
- **Verification Completed:**
  - `GET /health` returned `200 OK`
  - `POST /interviews/` returned `201 Created` (persisted to Neon PostgreSQL)
- **Current Cost-Saving State:** ECS service `altron-api-task-service` is scaled to `Desired tasks: 0` (paused) and the unused Aurora RDS cluster (`database-1` and `database-1-instance-1`) has been deleted to preserve Free Plan credits.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `PROJECT_NAME` | `Adaptive AI Interview Platform` | Display name of the platform |
| `BOT_NAME` | `Altron` | Name of the AI interviewer and evaluator bot |
| `LLM_PROVIDER` | `auto` | `bedrock`, `gemini`, or `auto` (`gemini` if `GEMINI_API_KEY` set, else `bedrock`) |
| `DATABASE_URL` | `postgresql+psycopg2://postgres:postgres@localhost:5432/adaptive_ai_interview_platform` | PostgreSQL connection string |
| `GEMINI_API_KEY` | `""` | Google Gemini API key (when using `gemini` or `auto`) |
| `GEMINI_MODEL` | `gemini-3.6-flash` | Primary Gemini model |
| `GEMINI_FALLBACK_MODEL` | `""` | First Gemini backup model used on limit/error |
| `GEMINI_FALLBACK_MODELS` | `gemini-2.5-flash,gemini-2.5-flash-lite,gemini-2.0-flash` | Ordered Gemini fallback model chain |
| `AWS_REGION` | `us-east-1` | AWS region for Amazon Bedrock Runtime |
| `BEDROCK_MODEL_ID` | `us.amazon.nova-pro-v1:0` | Primary Amazon Bedrock model or inference profile ID |
| `BEDROCK_FALLBACK_MODELS` | `us.amazon.nova-lite-v1:0,us.anthropic.claude-3-5-haiku-20241022-v1:0,us.meta.llama3-3-70b-instruct-v1:0` | Ordered Amazon Bedrock fallback model chain |
| `BEDROCK_MAX_TOKENS` | `2048` | Max output tokens for Bedrock Converse requests |
| `BEDROCK_TEMPERATURE` | `0.3` | Sampling temperature for Bedrock Converse requests |
| `LLM_MAX_RETRIES` | `2` | Retry attempts per model on transient 5xx errors |
| `LLM_MODEL_COOLDOWN_SECONDS` | `60` | Cooldown window for a rate-limited/exhausted model |
| `MAX_UPLOAD_SIZE_MB` | `10` | Maximum allowed size per uploaded file |
| `CORS_ORIGINS` | `http://localhost:8501,http://127.0.0.1:8501` | Allowed frontend origins |
| `LOG_LEVEL` | `INFO` | Logging verbosity |
| `LOG_FORMAT` | `console` | `console` or `json` |
| `BACKEND_URL` | `http://127.0.0.1:8000` | Backend base URL used by Streamlit frontend |

## API overview

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Liveness check |
| `GET` | `/health/ready` | Database readiness check |
| `POST` | `/interviews/` | Create an interview |
| `GET` | `/interviews/` | List interviews (paginated) |
| `GET` | `/interviews/{id}` | Get interview details |
| `POST` | `/interviews/{id}/upload` | Upload JD and/or syllabus (PDF, DOCX, TXT) |
| `GET` | `/interviews/{id}/search` | Query interview RAG knowledge base |
| `POST` | `/interviews/{id}/generate-questions` | Ad-hoc question generation |
| `POST` | `/interviews/{id}/start` | Generate first beginner question and start interview |
| `POST` | `/interviews/{id}/submit-answer` | Persist answer, evaluate, and generate next question |
| `POST` | `/interviews/{id}/resume` | Recover interrupted evaluation or question generation |
| `GET` | `/interviews/{id}/state` | Read current interview state and history |
| `GET` | `/interviews/{id}/report/candidate` | Generate candidate performance report |
| `GET` | `/interviews/{id}/report/quality` | Generate interview quality report |

## Running tests

```bash
venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Known Limitations & Architecture Decisions

### AWS Infrastructure & Free-Tier Trade-offs

1. **AWS Free Plan / "Hello World" Project Constraints:**
   - The AWS account runs on the simplified Free Plan (`Hello World` project), with CloudShell showing prolonged `"account verification in progress"`.
   - Upgrading/activating advanced features removes Free Plan spend limits irreversibly, so the account was kept on the Free Plan.
   - As a result, the pre-configured Aurora Serverless v2 cluster (`database-1`) enforced **IAM database authentication** with an **Internet access gateway** (`No VPC configured`), and the **Database authentication / Credentials management** settings were locked/greyed out in the RDS console.
2. **Database Migration (Aurora → Neon Postgres):**
   - To keep the project 100% free-tier compatible with standard password authentication (`psycopg2` + SQLAlchemy), the database was migrated to **Neon PostgreSQL (Free Tier)** and the old Aurora cluster (`database-1` / `database-1-instance-1`) was deleted.
   - SQLAlchemy requires the `postgresql+psycopg2://` driver prefix (Neon provides `postgresql://` by default, so the secret uses `postgresql+psycopg2://...?sslmode=require&channel_binding=require`).
3. **Ephemeral Public IP & Port `8000`:**
   - Accessing the API requires explicitly specifying port `:8000` (e.g., `http://<PUBLIC_IP>:8000/docs`) and ensuring inbound Custom TCP port `8000` is open in security group `altron-api-sg` (`0.0.0.0/0`).
   - Because there is no Application Load Balancer or custom domain attached, the task's public IP changes whenever `altron-api-task-service` is scaled back up from `0` to `1`.
4. **Manual Scale-to-Zero for Credit Preservation:**
   - To avoid burning Free Plan credits on 24/7 Fargate compute, `Desired tasks` is kept at `0` when not actively demoing.
   - **Cost breakdown while paused:** AWS Secrets Manager incurs a small nominal fee (~$0.40/month) while kept active so `adaptive-ai-interview/database-url` does not need to be recreated; Neon PostgreSQL scales to zero automatically at $0; Amazon Bedrock is pay-per-request ($0 when idle).

### Application Limitations

- **No authentication or RBAC**: Interviews are accessed by `interview_id` without user accounts, JWT auth, or separate HR/candidate permissions; deploy behind an authenticated gateway or add auth before exposing publicly.
- **Text-only interviews (no voice, video, or code sandbox)**: Candidates answer in text only; there is no audio/video streaming, proctoring, or live code execution environment.
- **No server-side timer enforcement**: `duration_minutes` is stored as interview metadata, but sessions are not automatically locked or submitted when time expires.
- **Local disk storage for uploads & ChromaDB**: Uploaded documents (`documents/`) and vector embeddings (`vector_store/`) are persisted locally; multi-replica cloud deployments require shared storage (e.g., Amazon EFS) or migrating to S3 and a hosted vector database.
- **Per-process model cooldowns & no DB migrations**: Rate-limit cooldown state is stored in memory per worker process, and tables are created via SQLAlchemy `create_all()` rather than versioned Alembic migrations.
- **No OCR for scanned PDFs**: Document parsing extracts embedded text from PDF, DOCX, and TXT files only; image-only/scanned PDFs produce empty text.
- **Synchronous LLM calls & lexical deduplication**: Answer evaluation and question generation run synchronously during HTTP requests, and cross-interview duplicate filtering uses normalized string/token similarity rather than semantic embedding matching.
