# MindCare AI — Backend (Phase 3: Dynamic AI Conversation)

A production-style FastAPI backend for the MindCare AI mental health support chatbot.

> **Phase 1** ✅ — Clean backend foundation (auth, sessions, PHQ-9/GAD-7, dashboard)
> **Phase 2** ✅ — Real ML/NLP pipeline: emotion detection, risk assessment, safety layer
> **Phase 3** 🔜 — Generative AI responses (LLM + streaming + conversation memory)

---

## Architecture — Phase 2

```
Frontend (HTML/CSS/JS)
        ↓  HTTP fetch()
    FastAPI (main.py)
        ↓
    Authentication (JWT + bcrypt)
        ↓
    API Routes  (/api/auth  /api/chat  /api/screening  /api/dashboard)
        ↓
    Chat Service
        ↓
    NLP Preprocessing (nlp_service.py)
        ↓  normalise · expand contractions · validate · length-cap
    Emotion Classifier (emotion_service.py)
        ↓  TF-IDF + SVM  [90.3% test accuracy]
    Risk Engine (risk_service.py)
        ↓  deterministic rules + emotion floor + screening history
    Safety Layer (safety_service.py)
        ↓  NORMAL / SUPPORTIVE / HIGH_RISK / CRITICAL routing
    Repository → SQLAlchemy ORM → SQLite (dev) / PostgreSQL (prod)
```

**Phase 3 (next):**
```
Safety Layer
    ↓
LLM Generation  (Gemini / OpenAI — streaming)
    ↓
Conversation Memory
    ↓
"Thinking..." UI
```

---

## Project Structure

```
mindcare-ai/
│
├── frontend/
│   └── mindcare-frontend.html     ← SPA served by FastAPI
│
├── backend/
│   ├── main.py                    ← FastAPI app, CORS, routers, static serving
│   ├── config.py                  ← Settings from .env (pydantic-settings)
│   │
│   ├── api/
│   │   ├── auth.py                ← /api/auth/*
│   │   ├── chat.py                ← /api/chat/*
│   │   ├── screening.py           ← /api/screening/*
│   │   ├── dashboard.py           ← /api/dashboard/*
│   │   └── data.py                ← /api/data
│   │
│   ├── database/
│   │   ├── database.py            ← SQLAlchemy engine + session factory
│   │   ├── models.py              ← ORM models (6 tables)
│   │   └── repository.py         ← All DB queries (never in routes/services)
│   │
│   ├── schemas/
│   │   ├── auth.py                ← Pydantic request/response schemas
│   │   ├── chat.py
│   │   ├── screening.py
│   │   └── dashboard.py
│   │
│   ├── services/
│   │   ├── auth_service.py        ← Registration, login, guest sessions
│   │   ├── chat_service.py        ← Session management, message handling, emotion detection
│   │   └── screening_service.py  ← PHQ-9 / GAD-7 scoring
│   │
│   └── utils/
│       └── security.py            ← bcrypt password hashing, JWT
│
├── ml/                            ← Phase 2: ML models, training, datasets
├── saved_models/                  ← Phase 2: serialised model weights
│
├── tests/
│   ├── conftest.py                ← in-memory SQLite fixtures
│   ├── test_auth.py
│   ├── test_chat.py
│   ├── test_screening.py
│   ├── test_dashboard.py
│   └── test_data.py
│
├── requirements.txt
├── .env.example
└── README.md
```

---

## Database Schema

| Table | Description |
|---|---|
| `users` | Accounts (name, email, bcrypt hash, is_guest flag) |
| `chat_sessions` | Conversation containers (user → many sessions) |
| `messages` | Individual messages (role: user/assistant/system) |
| `emotion_results` | Emotion tag per user message (Phase 1: keyword lexicon) |
| `risk_results` | Risk level per user message (Phase 1: keyword detection) |
| `screenings` | PHQ-9 / GAD-7 results with answers stored as JSON |

All tables use `DateTime(timezone=True)` and integer PKs. Switching to PostgreSQL only requires changing `DATABASE_URL`.

---

## Installation

### 1. Clone / enter the project

```bash
cd "e:\Mindcare ai chatbot"
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate it

**Windows (PowerShell):**
```powershell
venv\Scripts\Activate.ps1
```

**Windows (CMD):**
```cmd
venv\Scripts\activate.bat
```

**macOS / Linux:**
```bash
source venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure environment

```bash
copy .env.example .env
```

Edit `.env` — at minimum change `SECRET_KEY`:

```env
DATABASE_URL=sqlite:///./mindcare.db
SECRET_KEY=your-long-random-secret-here
ALGORITHM=HS256
ACCESS_TOKEN_EXPIRE_MINUTES=43200
ALLOWED_ORIGINS=http://localhost:8000,http://127.0.0.1:8000
```

Generate a secure key:
```bash
python -c "import secrets; print(secrets.token_hex(32))"
```

### 6. Start the server

```bash
uvicorn backend.main:app --reload
```

The database is created automatically on first startup.

Open **http://localhost:8000** — the frontend loads directly.

API docs: **http://localhost:8000/api/docs**

---

## API Endpoints

### Authentication

| Method | Path | Auth | Description |
|---|---|---|---|
| `POST` | `/api/auth/register` | — | Register new account |
| `POST` | `/api/auth/login` | — | Login, receive JWT |
| `POST` | `/api/auth/logout` | JWT | Client-side token invalidation |
| `POST` | `/api/auth/guest` | — | Create temporary guest session |
| `GET` | `/api/auth/me` | JWT | Current user profile |

### Chat

| Method | Path | Auth | Description |
|---|---|---|---|
| `POST` | `/api/chat/sessions` | JWT | Create chat session |
| `GET` | `/api/chat/sessions` | JWT | List user's sessions |
| `GET` | `/api/chat/sessions/{id}` | JWT | Get session + messages |
| `DELETE` | `/api/chat/sessions/{id}` | JWT | Delete session |
| `POST` | `/api/chat/message` | JWT | Send message, get response |

### Screening

| Method | Path | Auth | Description |
|---|---|---|---|
| `GET` | `/api/screening/phq9` | — | PHQ-9 questions + options |
| `POST` | `/api/screening/phq9` | JWT | Submit + score PHQ-9 |
| `GET` | `/api/screening/gad7` | — | GAD-7 questions + options |
| `POST` | `/api/screening/gad7` | JWT | Submit + score GAD-7 |
| `GET` | `/api/screening/history` | JWT | All past results |

### Dashboard

| Method | Path | Auth | Description |
|---|---|---|---|
| `GET` | `/api/dashboard/summary` | JWT | Stat cards |
| `GET` | `/api/dashboard/emotions` | JWT | Emotion distribution |
| `GET` | `/api/dashboard/screenings` | JWT | Scores over time |
| `GET` | `/api/dashboard/risk` | JWT | Risk level history |

### Data

| Method | Path | Auth | Description |
|---|---|---|---|
| `GET` | `/api/data` | JWT | All user data |
| `DELETE` | `/api/data` | JWT | Delete all user data |

---

## Authentication Flow

1. Frontend calls `POST /api/auth/login` or `/register` or `/guest`
2. Backend returns `{ access_token, user }` — JWT signed with `SECRET_KEY`
3. Frontend stores token in `localStorage` as `mc_token`
4. Every subsequent request sends `Authorization: Bearer <token>`
5. FastAPI resolves token → user ID → DB user via `get_current_user` dependency
6. User never sends their own ID — backend always determines it from the token

---

## Running Tests

```bash
pytest tests/ -v
```

Tests use an **in-memory SQLite database** — no persistent state, no cleanup needed.

```bash
# Run specific test file
pytest tests/test_auth.py -v

# With coverage (install pytest-cov first)
pip install pytest-cov
pytest tests/ --cov=backend --cov-report=term-missing
```

### Test coverage includes:
- User registration + duplicate detection
- Login + invalid credentials
- JWT-protected endpoints (with/without token)
- Guest sessions
- Chat session creation + ownership
- Cross-user session isolation (security)
- Message storage + emotion/risk detection
- PHQ-9 / GAD-7 scoring + safety flags
- Screening validation (wrong count, invalid values)
- Dashboard (empty + populated states)
- Data GET + DELETE + user isolation

---

## Frontend Changes (vs. original)

The visual design is **100% preserved**. Only the JavaScript was updated:

| Area | Before | After |
|---|---|---|
| Auth | Fake (any email/password accepted) | Real `POST /api/auth/login` |
| Registration | No-op (no password check) | Real `POST /api/auth/register` |
| Guest mode | `{name:'Guest', email:'guest@local'}` | Real DB account via `/api/auth/guest` |
| Token storage | `mc_user` object in localStorage | `mc_token` JWT in localStorage |
| Chat | `mc_chat` localStorage array | `POST /api/chat/message` + session API |
| Emotion tags | Client-side keyword matching | Returned from backend in message response |
| Screening | `mc_screenings` localStorage array | `POST /api/screening/phq9` or `/gad7` |
| Dashboard | Computed from localStorage | `GET /api/dashboard/*` |
| Data page | Reads localStorage | `GET /api/data` |
| Clear data | Wipes localStorage | `DELETE /api/data` (server-side) |
| Error display | None | Error toast + inline form errors |

---

## Security

- Passwords hashed with **bcrypt** (passlib) — never stored or returned in plaintext
- JWT tokens signed with `SECRET_KEY` from `.env` — never hard-coded
- All user-data endpoints enforce ownership via the `get_current_user` dependency
- SQLAlchemy ORM used throughout — no raw SQL string concatenation
- CORS configured via `ALLOWED_ORIGINS` env var
- Credential rejection is constant-time (prevents timing attacks)
- Internal errors never exposed to clients (global exception handler)
- Password hashes never appear in any API response

---

## Switching to PostgreSQL

1. Install: `pip install psycopg2-binary`
2. Update `.env`:
   ```env
   DATABASE_URL=postgresql+psycopg2://user:password@localhost:5432/mindcare
   ```
3. Restart — SQLAlchemy handles the rest

---

## What Remains for Phase 2

- ~~Replace `detect_emotion()` in `chat_service.py` with ML classifier~~ ✅ Done
- ~~Add risk assessment service~~ ✅ Done (hybrid rules + emotion floor)
- ~~Add safety layer~~ ✅ Done (NORMAL/SUPPORTIVE/HIGH_RISK/CRITICAL routing)
- ~~Train models on real dataset~~ ✅ Done (dair-ai/emotion, 20k samples)

---

## Phase 2 — ML Pipeline

### Emotion Detection

| Model | Test Accuracy | F1 | Notes |
|---|---|---|---|
| TF-IDF + SVM (calibrated) | **90.3%** | 90.2% | **Production model** |
| TF-IDF + Logistic Regression | 88.3% | 88.3% | Baseline |
| DistilBERT (zero-shot via BART-NLI) | evaluable via script | — | See evaluate_transformers.py |
| RoBERTa (fine-tuned) | evaluable via script | — | See evaluate_transformers.py |

**Emotion taxonomy (7 classes):**
`neutral` · `calm` · `anxious` · `low` · `frustrated` · `distressed` · `hopeless`

**Dataset:** `dair-ai/emotion` (HuggingFace, 20k samples) + `ml/datasets/crisis_supplement.csv` (155 curated crisis/distress/hopeless examples)

### Risk Assessment

Hybrid engine — three inputs combined:
1. **Deterministic rules** — 20+ regex patterns with assigned severity (MODERATE/HIGH/CRITICAL)
2. **Emotion floor** — each emotion class sets a minimum score floor
3. **Screening history** — PHQ-9 item 9 or high GAD-7 adds a context bonus

Figurative context detection prevents gaming: `"I killed myself in Minecraft"` ≠ `"I want to kill myself"`

Risk levels: `LOW` (< 0.30) · `MODERATE` (0.30–0.55) · `HIGH` (0.55–0.75) · `CRITICAL` (≥ 0.75)

### Safety Layer

Routes: `NORMAL` → `SUPPORTIVE` → `HIGH_RISK` → `CRITICAL`

- **CRITICAL**: Fully controlled reply with KIRAN (1800-599-0019) + Vandrevala Foundation crisis lines
- **HIGH_RISK**: Controlled empathetic reply + crisis lines
- **SUPPORTIVE**: Emotion-specific supportive text, no crisis lines
- **NORMAL**: Conversational prompts

The safety layer always executes before any reply generation. LLM cannot respond before safety routing is complete (Phase 3 will inherit this constraint).

### Run Phase 2 training pipeline

```powershell
# 1 — Install ML deps
.\venv\Scripts\python.exe -m pip install -r requirements-ml.txt

# 2 — Download dataset and prepare splits
.\venv\Scripts\python.exe ml/training/prepare_dataset.py

# 3 — Train baseline models
.\venv\Scripts\python.exe ml/training/train_tfidf_lr.py
.\venv\Scripts\python.exe ml/training/train_tfidf_svm.py

# 4 — Compare models
.\venv\Scripts\python.exe ml/training/evaluate_models.py

# 5 — (Optional) Evaluate transformers — zero-shot, no GPU needed
.\venv\Scripts\python.exe ml/training/evaluate_transformers.py --mode zeroshot --model distilbert

# 6 — (Optional) Fine-tune DistilBERT — GPU recommended
.\venv\Scripts\python.exe ml/training/evaluate_transformers.py --mode finetune --model distilbert
```

### Phase 2 API response format

`POST /api/chat/message` now returns:

```json
{
  "user_message": { "id": 1, "role": "user", "content": "...", "emotion": "anxious", "emotion_confidence": 0.982, "risk_level": "LOW" },
  "assistant_message": { "id": 2, "role": "assistant", "content": "..." },
  "analysis": {
    "emotion": { "label": "anxious", "confidence": 0.982, "model": "tfidf_svm" },
    "risk":    { "level": "LOW", "score": 0.18, "category": null, "signals": [] },
    "safety":  { "route": "NORMAL", "flagged": false, "crisis_resources_shown": false }
  }
}
```

### Reset DB (required when upgrading from Phase 1)

The `risk_results` table gained two new columns (`safety_route`, `signals`). SQLAlchemy's `create_all` does not add columns to existing tables. Delete the old database first:

```powershell
Remove-Item mindcare.db, mindcare.db-shm, mindcare.db-wal -Force -ErrorAction SilentlyContinue
# Then start the server — it recreates the schema automatically
.\venv\Scripts\python.exe -m uvicorn backend.main:app --reload
```

---

## Phase 3 — Dynamic AI Conversation Engine

Every assistant reply is **generated dynamically** by Google Gemini from the real
conversation. There are no predefined reply dictionaries and no random canned replies.

### Message pipeline (runs once per message)

```text
User → FastAPI → JWT auth → session ownership check → store user message
     → NLP preprocess → emotion (TF-IDF+SVM, loaded once) → risk engine
     → safety layer (decides route) → load last N messages (context window)
     → Gemini (streamed) → SSE chunks to browser → store assistant reply + metadata
```

### Safety-aware generation

The **safety layer decides** what kind of reply is allowed. The LLM never makes that decision.

| Risk | Route | What happens |
|---|---|---|
| LOW | `NORMAL` | Natural supportive conversation |
| MODERATE | `SUPPORTIVE` | Validation + gentle suggestion of real-world support |
| HIGH | `HIGH_RISK` | Constrained prompt + KIRAN helpline footer appended |
| CRITICAL | `CRITICAL` | **LLM is NOT called.** A fixed crisis-safety reply (112 / KIRAN 1800-599-0019) is streamed |

The system prompt lives in `backend/services/llm_service.py` (not in the route handlers).
Emotion and risk are passed to the model as a short structured context note. The note is never shown to the user.

### Setup

```powershell
pip install -r requirements.txt          # installs google-genai (Python 3.10 → v2.33.x)
```

Get a free key at https://aistudio.google.com/app/apikey and set it in `.env`:

```env
GEMINI_API_KEY=AIza...your key...
GEMINI_MODEL_NAME=gemini-2.0-flash
MAX_CONTEXT_MESSAGES=10        # recent messages sent as memory (0 = none)
```

The API key is read **only on the backend**. It is never sent to the frontend.

**No key?** The app still works. Replies fall back to the safety layer's controlled
responses, and the full analysis pipeline still runs.

### Endpoints

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/chat/message` | Full pipeline, returns the complete reply as JSON |
| POST | `/api/chat/stream` | Full pipeline, streams the reply via **Server-Sent Events** |

SSE event sequence:

```text
data: {"type":"analysis","message_id":12,"emotion":{...},"risk":{...},"safety":{...}}
data: {"type":"chunk","text":"It sounds like "}
data: {"type":"chunk","text":"today has been heavy..."}
data: {"type":"done","message_id":13,"session_id":4}
data: {"type":"error","detail":"I'm having trouble generating a response right now. Please try again."}
```

### Error handling

Timeouts, rate limits (429), invalid keys, and model failures are logged server-side
and mapped to a friendly message. Stack traces are never sent to the client.

### Conversation memory

`chat_service.load_context()` loads the last `MAX_CONTEXT_MESSAGES` messages of the
session in chronological order. Older history is not sent. This keeps the hook in place for
adding summarisation of older turns later.

### Tests

```powershell
.\venv\Scripts\python.exe -m pytest tests/ -v
```

`tests/test_llm.py` covers the prompt, the context note, the history/step formatting and the error
mapping. `tests/test_streaming.py` covers SSE order, auth, ownership, the CRITICAL bypass and the context window.
The LLM is mocked, so no API key is needed for tests.

---

## UI Improvements, Validated Screening & Conversational Intelligence

### 1. Clean UI & Standard Browser Cursor
- All custom magnetic cursor elements (`#cursor-dot`, `#cursor-ring`) and `cursor:none` styles have been removed.
- Standard OS/browser cursors (`default`, `pointer`, `text`) are used throughout.
- Technical emotion badges, confidence percentages, and risk classification pills are hidden from the user-facing chat bubbles while the full backend NLP, emotion, risk, and safety pipeline continues running and logging to the database.

### 2. Name Recognition & User-Controlled Conversation Memory
- `backend/services/profile_service.py` extracts explicitly stated first names (`"Hello, I am Anuj"`, `"My name is Anuj"`, `"I'm Anuj"`, `"You can call me Anuj"`, `"People call me Anuj"`) and coarse non-sensitive background (`"I am a university student"`), while rejecting feelings/states (`"I am stressed"`, `"I am having trouble sleeping"`), negations, and possessives.
- Stored in the `user_profiles` table (`preferred_name`, `facts`, `memory_enabled`) and injected into the LLM system prompt so the assistant remembers the user's name and connects follow-up turns (e.g., exam preparation → trouble concentrating or sleeping).
- Privacy controls (`GET / PATCH / DELETE /api/profile` and the **Your data** page) let the user toggle memory off or erase remembered details at any time.

### 3. Validated PHQ-9 & GAD-7 Screening + Item-9 Safety Check-In
- Official PHQ-9 (9 items, 0–27, Kroenke, Spitzer & Williams) and GAD-7 (7 items, 0–21, Spitzer et al., 2006) items are served with exact validated wording alongside clearly labelled plain-language helper guides.
- Supports both **All questions** and **One at a time** modes, plus the separate unscored **Functional-Impact question**.
- Answering PHQ-9 Question 9 above `0` opens a non-alarmist safety check-in (`POST /api/screening/{id}/safety-followup`) that routes to `SUPPORTIVE`, `HIGH_RISK`, or `CRITICAL` and provides immediate crisis helpline resources.

### 4. Interactive Native Dashboard (`GET /api/dashboard/screening-analytics`)
- Built with **Chart.js** using real database records (no Power BI licensing or external embed dependencies required).
- Includes instrument & date-range filters, dedicated PHQ-9 and GAD-7 summary cards with standard severity reference tables, previous score & delta badges, individual item score breakdowns, 5 interactive charts (PHQ-9 trend, GAD-7 trend, PHQ-9 vs GAD-7 % comparison, severity distribution, and item score distribution), and a full screening history table.
