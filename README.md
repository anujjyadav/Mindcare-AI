# MindCare AI — Mental Health Support Chatbot

MindCare AI is a full-stack mental health support web application built with **FastAPI**, **SQLAlchemy**, **scikit-learn** , **Google Gemini (`google-genai`)**, and an interactive single-page web interface. It combines natural, context-aware conversational support with validated **PHQ-9** and **GAD-7** clinical screening workflows, an interactive **Chart.js** analytics dashboard, and a multi-layered safety and risk assessment pipeline.

> **Disclaimer:** MindCare AI is an informational and emotional support tool. It is **not** a licensed therapist, does **not** provide medical diagnoses, and cannot replace professional mental health care or emergency services. If you are in immediate danger, contact emergency services (**112** in India, **911** in the US) or a 24/7 crisis helpline (**KIRAN Mental Health Helpline: 1800-599-0019**).

---

## Key Features

- **Natural Streaming Conversations (SSE)**
  - Real-time server-sent event (SSE) streaming via Google Gemini (`google-genai`), with a context-aware offline fallback composer when no API key is configured.
  - Clean, distraction-free chat interface — internal ML emotion/risk metrics run quietly on the backend without cluttering user-facing messages.
- **Name Recognition & Conversational Memory**
  - Recognizes natural self-introductions (e.g., *"Hello, I am Anuj"*, *"My name is Anuj and I am a university student"*) and remembers context across turns and sessions.
  - User-controlled privacy settings to view, toggle, or clear remembered personal details at any time.
- **ML/NLP Emotion, Risk & Safety Pipeline**
  - **NLP Preprocessing:** Text normalization, contraction expansion, and input validation.
  - **Emotion Classification:** Lightweight TF-IDF + LinearSVC / Logistic Regression models (`saved_models/`) with keyword fallback.
  - **Hybrid Risk Engine:** Combines deterministic crisis-signal detection, emotion floors, and recent screening history.
  - **Safety Routing (`NORMAL` / `SUPPORTIVE` / `HIGH_RISK` / `CRITICAL`):** `CRITICAL` messages bypass the LLM entirely and return controlled crisis guidance immediately.
- **Validated PHQ-9 & GAD-7 Screening**
  - Official 9-item **PHQ-9** (depression, 0–27) and 7-item **GAD-7** (anxiety, 0–21) instruments with plain-English helper descriptions, step-by-step or full-list views, and a separate unscored functional-impact question.
  - Dedicated **PHQ-9 Question 9** safety check-in workflow with structured follow-up questions and escalation guidance.
- **Interactive Analytics Dashboard**
  - Powered by live backend API data and **Chart.js**: score trends over time, PHQ-9 vs. GAD-7 comparison, severity distribution, individual question score breakdowns, session-to-session deltas, and date/instrument filters.
- **Authentication & Data Control**
  - JWT + bcrypt authentication (`register`, `login`, `guest` sessions) with strict per-user data isolation, full data export, and account/data deletion.

---

## Architecture

```text
Frontend SPA (HTML / CSS / JS / Chart.js)
        │  HTTP fetch() & SSE (/api/chat/stream)
        ▼
FastAPI Application (backend/main.py)
        ├── Auth & Profile   (/api/auth, /api/profile, /api/data)
        ├── Screening        (/api/screening — PHQ-9, GAD-7, Q9 Safety)
        ├── Dashboard        (/api/dashboard — live analytics)
        └── Chat Pipeline    (/api/chat)
                ├── 1. NLP Preprocessing    (nlp_service.py)
                ├── 2. Emotion Classifier   (emotion_service.py — TF-IDF + SVM/LR)
                ├── 3. Hybrid Risk Engine   (risk_service.py)
                ├── 4. Safety Router        (safety_service.py)
                ├── 5. Memory & Context     (profile_service.py + DB history)
                └── 6. LLM Generation       (llm_service.py — Gemini / fallback)
                        │
                        ▼
        SQLAlchemy ORM → SQLite (dev) / PostgreSQL (prod)
```

---

## Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Backend** | Python 3.10+, FastAPI, Uvicorn, Pydantic v2, SQLAlchemy 2.0 |
| **AI & ML** | Google Gemini (`google-genai`), scikit-learn, joblib, NumPy, NLTK |
| **Frontend** | Vanilla HTML5 / CSS3 / JavaScript SPA, Chart.js |
| **Auth & Security** | JWT (`python-jose`), bcrypt (`passlib`), CORS middleware |
| **Database** | SQLite (default local), PostgreSQL-ready via `DATABASE_URL` |
| **Testing** | pytest, pytest-asyncio, FastAPI `TestClient` |

---

## Project Structure

```text
mindcare-ai/
├── backend/
│   ├── main.py                  # FastAPI entry point, CORS, routers, SPA serving
│   ├── config.py                # Pydantic settings loaded from .env
│   ├── api/                     # Route handlers (auth, chat, screening, dashboard, profile, data)
│   ├── database/                # SQLAlchemy models, engine, migrations, repository
│   ├── schemas/                 # Pydantic request/response schemas
│   ├── services/                # Business logic, NLP/ML, risk, safety, LLM, memory
│   └── utils/                   # JWT & password hashing helpers
├── frontend/
│   ├── mindcare-frontend.html   # Single-page web application
│   └── mindcare_bg_human.jpg    # Static UI asset
├── ml/
│   ├── datasets/                # Training & crisis supplement datasets
│   ├── training/                # Dataset prep, TF-IDF LR/SVM & transformer evaluation scripts
│   └── notebooks/               # Experiment notebooks
├── saved_models/                # Serialized TF-IDF + SVM / LR emotion models
├── tests/                       # Unit and integration test suite
├── .env.example                 # Environment variables template
├── requirements.txt             # Core runtime + Gemini SDK dependencies
├── requirements-ml.txt          # Optional ML training dependencies
└── pytest.ini                   # Pytest configuration
```

---

## Getting Started

### 1. Prerequisites

- Python **3.10+**
- (Optional) A free Google Gemini API key from [Google AI Studio](https://aistudio.google.com/app/apikey)

### 2. Clone & Create Virtual Environment

```bash
git clone https://github.com/anujjyadav/mindcare-ai.git
cd mindcare-ai
python -m venv venv
```

Activate the virtual environment:

- **Windows (PowerShell):**
  ```powershell
  .\venv\Scripts\Activate.ps1
  ```
- **macOS / Linux:**
  ```bash
  source venv/bin/activate
  ```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Copy `.env.example` to `.env` and update the values:

```bash
cp .env.example .env
```

Key settings in `.env`:

| Variable | Description | Default |
| :--- | :--- | :--- |
| `DATABASE_URL` | SQLAlchemy database URI | `sqlite:///./mindcare.db` |
| `SECRET_KEY` | Strong random secret for JWT signing | *(change in production)* |
| `PRODUCTION_EMOTION_MODEL` | `tfidf_svm`, `tfidf_lr`, or `keyword_fallback` | `tfidf_lr` |
| `GEMINI_API_KEY` | Google Gemini API key (leave blank for offline fallback) | `""` |
| `GEMINI_MODEL_NAME` | Gemini model ID (e.g. `gemini-2.0-flash`) | `gemini-1.5-flash` |
| `MAX_CONTEXT_MESSAGES` | Recent messages passed to the LLM for memory | `10` |

### 5. Run the Application

```bash
uvicorn backend.main:app --reload
```

- **Web App:** http://127.0.0.1:8000
- **Interactive API Docs (Swagger UI):** http://127.0.0.1:8000/api/docs
- **ReDoc:** http://127.0.0.1:8000/api/redoc

The SQLite database tables and schema migrations are initialized automatically on startup.

---

## API Overview

| Group | Endpoints |
| :--- | :--- |
| **Auth** | `POST /api/auth/register`, `POST /api/auth/login`, `POST /api/auth/guest`, `POST /api/auth/logout`, `GET /api/auth/me` |
| **Chat** | `POST /api/chat/sessions`, `GET /api/chat/sessions`, `GET /api/chat/sessions/{id}`, `DELETE /api/chat/sessions/{id}`, `POST /api/chat/message`, `POST /api/chat/stream` |
| **Screening** | `GET/POST /api/screening/phq9`, `GET/POST /api/screening/gad7`, `GET /api/screening/history`, `POST /api/screening/{id}/safety-followup` |
| **Dashboard** | `GET /api/dashboard/screening-analytics`, `GET /api/dashboard/summary`, `GET /api/dashboard/emotions`, `GET /api/dashboard/screenings`, `GET /api/dashboard/risk` |
| **Profile & Data** | `GET/PATCH/DELETE /api/profile`, `GET/DELETE /api/data` |

---

## Screening Scoring Reference

- **PHQ-9** (*Kroenke, Spitzer & Williams, 2001* — 9 items, score 0–27):
  `0–4` Minimal · `5–9` Mild · `10–14` Moderate · `15–19` Moderately severe · `20–27` Severe
- **GAD-7** (*Spitzer et al., 2006* — 7 items, score 0–21):
  `0–4` Minimal · `5–9` Mild · `10–14` Moderate · `15–21` Severe

The additional functional-impact question is recorded separately and does not contribute to the total PHQ-9 or GAD-7 score.

---

## Running Tests

```bash
pytest
```

The test suite covers authentication, chat sessions, SSE streaming, NLP preprocessing, emotion classification, risk & safety routing, PHQ-9/GAD-7 boundaries and Q9 safety follow-ups, conversational memory, dashboard analytics, and UI checks.

---

## Training ML Emotion Models (Optional)

Pre-trained TF-IDF models are included in `saved_models/`. To retrain or evaluate from scratch:

```bash
pip install -r requirements-ml.txt
python ml/training/prepare_dataset.py
python ml/training/train_tfidf_lr.py
python ml/training/train_tfidf_svm.py
python ml/training/evaluate_models.py
```

---

## Deployment

For cloud platforms such as **Render** or **Railway**:

- **Build command:** `pip install -r requirements.txt`
- **Start command:** `uvicorn backend.main:app --host 0.0.0.0 --port $PORT`
- **Environment variables:** Set `SECRET_KEY`, `GEMINI_API_KEY`, `ALLOWED_ORIGINS`, and a persistent `DATABASE_URL` (PostgreSQL recommended for production).
#   M i n d c a r e - A I 
 
 #   M i n d c a r e - A I 
 
 
