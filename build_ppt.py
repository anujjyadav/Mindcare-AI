"""
MindCare AI — PPT Builder
Creates the updated "Mental health support ppt (1).pptx" with all
Phase 1, 2, and 3 content: features, algorithms, architecture, dataset, API,
safety layer, LLM integration, and results.
"""
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt
import copy

# ── Color palette ──────────────────────────────────────────────────────────────
GREEN_DARK  = RGBColor(0x2C, 0x4A, 0x3A)   # dark moss
GREEN_MID   = RGBColor(0x3F, 0x63, 0x50)   # moss
GREEN_LIGHT = RGBColor(0xDC, 0xE6, 0xDD)   # moss tint
CLAY        = RGBColor(0xB4, 0x73, 0x5C)   # clay accent
AMBER       = RGBColor(0xB4, 0x84, 0x2E)   # amber
ROSE        = RGBColor(0xAD, 0x4F, 0x4F)   # rose / critical
WHITE       = RGBColor(0xFF, 0xFF, 0xFF)
OFF_WHITE   = RGBColor(0xF5, 0xF7, 0xF3)
INK         = RGBColor(0x1E, 0x2A, 0x22)
INK_SOFT    = RGBColor(0x51, 0x60, 0x4F)
SLIDE_BG    = RGBColor(0xEE, 0xF1, 0xEC)


# ── Helpers ────────────────────────────────────────────────────────────────────

def set_bg(slide, color: RGBColor):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_textbox(slide, left, top, width, height, text,
                font_size=18, bold=False, color=INK,
                bg_color=None, align=PP_ALIGN.LEFT,
                italic=False, wrap=True):
    txBox = slide.shapes.add_textbox(
        Inches(left), Inches(top), Inches(width), Inches(height)
    )
    tf = txBox.text_frame
    tf.word_wrap = wrap
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.size = Pt(font_size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    if bg_color:
        txBox.fill.solid()
        txBox.fill.fore_color.rgb = bg_color
    return txBox


def add_title_bar(slide, title_text, subtitle_text=""):
    """Dark banner at top with title."""
    bar = slide.shapes.add_shape(
        1,  # MSO_SHAPE_TYPE.RECTANGLE
        Inches(0), Inches(0), Inches(14.22), Inches(1.45)
    )
    bar.fill.solid()
    bar.fill.fore_color.rgb = GREEN_DARK
    bar.line.fill.background()

    txBox = slide.shapes.add_textbox(Inches(0.3), Inches(0.1), Inches(13.5), Inches(1.25))
    tf = txBox.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    r = p.add_run()
    r.text = title_text
    r.font.size = Pt(34)
    r.font.bold = True
    r.font.color.rgb = WHITE

    if subtitle_text:
        p2 = tf.add_paragraph()
        p2.alignment = PP_ALIGN.LEFT
        r2 = p2.add_run()
        r2.text = subtitle_text
        r2.font.size = Pt(14)
        r2.font.color.rgb = GREEN_LIGHT
        r2.font.italic = True


def add_bullet_box(slide, left, top, width, height,
                   heading, bullets, heading_color=GREEN_DARK,
                   bullet_color=INK, accent_color=GREEN_MID,
                   font_size=13.5, heading_size=16):
    """Rounded content card with heading + bullet points."""
    # Card background
    card = slide.shapes.add_shape(
        1, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    card.fill.solid()
    card.fill.fore_color.rgb = WHITE
    card.line.color.rgb = GREEN_LIGHT
    card.line.width = Pt(1)

    # Heading accent strip
    strip = slide.shapes.add_shape(
        1, Inches(left), Inches(top), Inches(0.06), Inches(height)
    )
    strip.fill.solid()
    strip.fill.fore_color.rgb = accent_color
    strip.line.fill.background()

    # Text content
    txBox = slide.shapes.add_textbox(
        Inches(left + 0.12), Inches(top + 0.08),
        Inches(width - 0.2), Inches(height - 0.15)
    )
    tf = txBox.text_frame
    tf.word_wrap = True

    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = heading
    r.font.size = Pt(heading_size)
    r.font.bold = True
    r.font.color.rgb = heading_color

    for bullet in bullets:
        p2 = tf.add_paragraph()
        p2.space_before = Pt(1)
        r2 = p2.add_run()
        r2.text = f"  •  {bullet}"
        r2.font.size = Pt(font_size)
        r2.font.color.rgb = bullet_color

    return txBox


def add_code_box(slide, left, top, width, height, code_text):
    """Dark code-block style box."""
    box = slide.shapes.add_shape(
        1, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    box.fill.solid()
    box.fill.fore_color.rgb = GREEN_DARK
    box.line.fill.background()

    txBox = slide.shapes.add_textbox(
        Inches(left + 0.15), Inches(top + 0.1),
        Inches(width - 0.25), Inches(height - 0.2)
    )
    tf = txBox.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = code_text
    r.font.size = Pt(11)
    r.font.color.rgb = GREEN_LIGHT
    r.font.name = "Courier New"
    return txBox


def footer(slide, page_num, total=22):
    """Page number + project name footer."""
    add_textbox(slide, 0, 10.35, 14.22, 0.3,
                f"MindCare AI — Chatbot for Mental Health Support  |  {page_num}/{total}",
                font_size=9, color=INK_SOFT, align=PP_ALIGN.CENTER)


# ══════════════════════════════════════════════════════════════════════════════
# Start from the built-in blank template (zero slides → no duplicate warnings)
# We preserve the widescreen 14.22×10.67 in dimensions from the original file.
# ══════════════════════════════════════════════════════════════════════════════
import os
_TEMPLATE = os.path.join(
    os.path.dirname(__file__),
    "venv", "Lib", "site-packages", "pptx", "templates", "default.pptx"
)
prs = Presentation(_TEMPLATE)
# Match original dimensions exactly
prs.slide_width  = Inches(14.22)
prs.slide_height = Inches(10.67)

W = prs.slide_width.inches   # 14.22
H = prs.slide_height.inches  # 10.67

# Use blank layout (index 6 usually)
blank_layout = prs.slide_layouts[6]


def new_slide():
    slide = prs.slides.add_slide(blank_layout)
    set_bg(slide, SLIDE_BG)
    return slide


# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 1 — Title / Cover
# ══════════════════════════════════════════════════════════════════════════════
s = new_slide()
set_bg(s, GREEN_DARK)

# Big green overlay circle (decorative)
circ = s.shapes.add_shape(9, Inches(9.5), Inches(-1.5), Inches(7), Inches(7))
circ.fill.solid(); circ.fill.fore_color.rgb = GREEN_MID
circ.line.fill.background()

# Institution
add_textbox(s, 0.5, 0.5, 13, 0.5,
            "Faculty of Science & Technology | Jagran School of Computer Application",
            font_size=13, color=GREEN_LIGHT, align=PP_ALIGN.CENTER)

# Main title
add_textbox(s, 0.8, 1.8, 12, 1.8,
            "MindCare AI", font_size=72, bold=True, color=WHITE, align=PP_ALIGN.CENTER)

# Subtitle
add_textbox(s, 0.8, 3.6, 12, 0.8,
            "Chatbot for Mental Health Support",
            font_size=26, color=GREEN_LIGHT, align=PP_ALIGN.CENTER, italic=True)

# Phases badge
add_textbox(s, 3.5, 4.6, 7, 0.55,
            "Phase 1 · Phase 2 · Phase 3   —   Complete System",
            font_size=15, color=AMBER, align=PP_ALIGN.CENTER, bold=True)

# Divider line (thin rectangle)
div = s.shapes.add_shape(1, Inches(2), Inches(5.4), Inches(10.2), Inches(0.04))
div.fill.solid(); div.fill.fore_color.rgb = GREEN_MID; div.line.fill.background()

# Supervision / team
add_textbox(s, 1, 5.6, 6, 1.8,
            "Under Supervision of:\nAsst. Prof. Shivangee Nagar\nDept. of CSE, JLU-FAST",
            font_size=14, color=GREEN_LIGHT)
add_textbox(s, 8, 5.6, 5, 1.8,
            "Presented by:\nAnuj Yadav (Jlu08469)\nAryan Soni (Jlu07925)",
            font_size=14, color=GREEN_LIGHT)

# Tech tags at bottom
for idx, tag in enumerate(["FastAPI", "Gemini AI", "TF-IDF + SVM", "SQLite", "SSE Streaming"]):
    add_textbox(s, 1.2 + idx * 2.4, 7.8, 2.2, 0.4, tag,
                font_size=11, color=WHITE, bg_color=GREEN_MID,
                align=PP_ALIGN.CENTER, bold=True)


# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 2 — Table of Contents
# ══════════════════════════════════════════════════════════════════════════════
s = new_slide()
add_title_bar(s, "Outline", "Complete presentation structure across all three phases")
footer(s, 2)

sections = [
    ("01", "Introduction & Motivation"),
    ("02", "Importance & Need"),
    ("03", "Phase 1 — Backend Foundation"),
    ("04", "Phase 2 — NLP & ML Pipeline"),
    ("05", "Phase 2 — Emotion Detection & Models"),
    ("06", "Phase 2 — Risk Assessment Engine"),
    ("07", "Phase 2 — Safety Layer & PHQ-9/GAD-7"),
    ("08", "Phase 3 — LLM & Streaming Architecture"),
    ("09", "Phase 3 — Conversation Memory & Context"),
    ("10", "Complete System Architecture"),
    ("11", "Technologies & Tech Stack"),
    ("12", "Algorithms & Concepts"),
    ("13", "Dataset & Model Evaluation"),
    ("14", "API Design"),
    ("15", "Database Schema"),
    ("16", "Frontend & User Experience"),
    ("17", "Authentication & Security"),
    ("18", "Testing Strategy"),
    ("19", "System Requirements"),
    ("20", "Results & Metrics"),
    ("21", "Conclusion"),
    ("22", "Future Work & Thank You"),
]

cols = [sections[:11], sections[11:]]
for ci, col in enumerate(cols):
    for ri, (num, title) in enumerate(col):
        lx = 0.4 + ci * 7.0
        ty = 1.6 + ri * 0.8
        add_textbox(s, lx, ty, 0.7, 0.65, num,
                    font_size=14, bold=True, color=WHITE,
                    bg_color=GREEN_MID, align=PP_ALIGN.CENTER)
        add_textbox(s, lx + 0.78, ty + 0.05, 6.0, 0.55, title,
                    font_size=13, color=INK)


# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 3 — Introduction
# ══════════════════════════════════════════════════════════════════════════════
s = new_slide()
add_title_bar(s, "Introduction", "What is MindCare AI and why it matters")
footer(s, 3)

add_bullet_box(s, 0.4, 1.6, 8.8, 2.2,
               "What is MindCare AI?",
               ["Full-stack AI chatbot for mental health support",
                "Dynamically generates empathetic responses using Google Gemini LLM",
                "Detects user emotions using trained ML classifiers (TF-IDF + SVM)",
                "Assesses risk using a hybrid deterministic + ML engine",
                "Enforces safety routing before any AI response is generated",
                "Provides standardised PHQ-9 & GAD-7 screening workflows"])

add_bullet_box(s, 0.4, 4.0, 8.8, 2.2,
               "Three-Phase Build",
               ["Phase 1 — Backend foundation: auth, sessions, DB, APIs, basic screening",
                "Phase 2 — Real NLP/ML pipeline: emotion detection, risk engine, safety layer",
                "Phase 3 — Dynamic AI: Gemini LLM, SSE streaming, conversation memory"],
               accent_color=CLAY)

add_bullet_box(s, 9.4, 1.6, 4.5, 4.7,
               "Key Innovation",
               ["Safety-first architecture — LLM cannot respond before safety check",
                "Context-aware emotion detection (figurative context handling)",
                "CRITICAL route bypasses LLM entirely — uses controlled response",
                "Crisis helplines (KIRAN 1800-599-0019) embedded in HIGH_RISK replies",
                "Conversation memory via configurable context window",
                "Real-time SSE streaming with typewriter effect"],
               accent_color=AMBER, heading_color=AMBER)


# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 4 — Importance & Need
# ══════════════════════════════════════════════════════════════════════════════
s = new_slide()
add_title_bar(s, "Importance & Need", "The mental health crisis and how AI can help")
footer(s, 4)

stats = [
    ("1 in 8", "people globally live with a mental disorder (WHO 2022)"),
    ("75%", "of mental health cases go untreated in low-income countries"),
    ("56%", "stigma barrier — people fear judgment when seeking help"),
    ("24/7", "AI chatbots provide round-the-clock accessible support"),
]
for i, (num, desc) in enumerate(stats):
    lx = 0.4 + (i % 2) * 7.0
    ty = 1.7 + (i // 2) * 2.4
    card = s.shapes.add_shape(1, Inches(lx), Inches(ty), Inches(6.5), Inches(2.1))
    card.fill.solid(); card.fill.fore_color.rgb = WHITE
    card.line.color.rgb = GREEN_LIGHT; card.line.width = Pt(1)
    add_textbox(s, lx + 0.2, ty + 0.1, 2, 1.5, num,
                font_size=44, bold=True, color=GREEN_MID)
    add_textbox(s, lx + 2.3, ty + 0.5, 4, 1, desc,
                font_size=14, color=INK_SOFT)

add_bullet_box(s, 0.4, 6.5, 13.4, 2.5,
               "Why an AI Chatbot?",
               ["Reduces stigma by offering anonymous, judgment-free conversations",
                "Accessible 24/7 — no appointments, no waiting lists",
                "Early detection using PHQ-9 / GAD-7 standardised screening instruments",
                "Escalates to human professionals / crisis lines for high-risk users",
                "Collects longitudinal data to help users track their emotional patterns"],
               accent_color=CLAY)


# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 5 — Contribution & Team
# ══════════════════════════════════════════════════════════════════════════════
s = new_slide()
add_title_bar(s, "Contribution & Role of Team Members")
footer(s, 5)

add_bullet_box(s, 0.4, 1.6, 6.6, 4.0,
               "Anuj Yadav (Jlu08469)",
               ["Backend architecture (FastAPI, SQLAlchemy, JWT auth)",
                "Database design and repository layer",
                "Phase 2 NLP pipeline: nlp_service, emotion_service",
                "TF-IDF + SVM / LR model training and evaluation",
                "Phase 3 LLM service integration (Google Gemini API)",
                "SSE streaming endpoint implementation",
                "Test suite design and execution (178 tests)"])

add_bullet_box(s, 7.2, 1.6, 6.6, 4.0,
               "Aryan Soni (Jlu07925)",
               ["Frontend design and UX (HTML/CSS/JavaScript)",
                "Screening UI: PHQ-9, GAD-7 interactive questionnaires",
                "Dashboard charts (Chart.js — emotion + screening trends)",
                "Phase 2 risk_service and safety_service implementation",
                "Crisis supplement dataset curation (155 rows)",
                "Phase 3 streaming frontend (SSE reader, typewriter effect)",
                "README documentation and setup guides"],
               accent_color=CLAY)

add_bullet_box(s, 0.4, 5.9, 13.4, 2.5,
               "Shared Contributions",
               ["System architecture across all three phases",
                "Safety layer policy design (NORMAL / SUPPORTIVE / HIGH_RISK / CRITICAL)",
                "End-to-end integration testing and bug resolution",
                "Presentation, report writing, and project supervision meetings"],
               accent_color=AMBER)


# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 6 — Phase 1: Backend Foundation
# ══════════════════════════════════════════════════════════════════════════════
s = new_slide()
add_title_bar(s, "Phase 1 — Backend Foundation", "Clean architecture: FastAPI · SQLite · JWT · Screening APIs")
footer(s, 6)

add_bullet_box(s, 0.4, 1.6, 4.2, 4.5,
               "Authentication",
               ["JWT-based stateless auth",
                "bcrypt password hashing (v4.2.1)",
                "30-day access tokens",
                "Guest mode support",
                "GET /api/auth/me to verify session",
                "All protected routes use Depends(get_current_user)"])

add_bullet_box(s, 4.8, 1.6, 4.2, 4.5,
               "Chat Sessions",
               ["POST /api/chat/sessions — create",
                "GET /api/chat/sessions — list",
                "GET /api/chat/sessions/{id} — detail",
                "DELETE /api/chat/sessions/{id}",
                "Session ownership enforced at DB layer",
                "Auto-title from first message"])

add_bullet_box(s, 9.6, 1.6, 4.2, 4.5,
               "Database (SQLite)",
               ["SQLAlchemy ORM with cascade deletes",
                "Tables: users, chat_sessions, messages,",
                "        emotion_results, risk_results,",
                "        screenings",
                "In-memory StaticPool for tests",
                "Zero migrations needed (create_all)"])

add_bullet_box(s, 0.4, 6.3, 8.5, 2.5,
               "Screening APIs (Phase 1 baseline)",
               ["GET /api/screening/phq9 — returns question set",
                "POST /api/screening/phq9 — backend scores answers (0–27)",
                "GET /api/screening/gad7 — returns question set",
                "POST /api/screening/gad7 — backend scores answers (0–21)",
                "Severity bands: Minimal / Mild / Moderate / Moderately Severe / Severe",
                "Safety flag set when PHQ-9 item 9 > 0 (suicidal ideation indicator)"])

add_bullet_box(s, 9.1, 6.3, 4.7, 2.5,
               "Phase 1 Test Results",
               ["64 / 64 tests passing before Phase 2",
                "Tests: auth, sessions, messages,",
                "       screening, dashboard, data",
                "conftest.py: in-memory SQLite + StaticPool",
                "No external service mocking required"],
               accent_color=CLAY)


# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 7 — Phase 2: NLP Pipeline Overview
# ══════════════════════════════════════════════════════════════════════════════
s = new_slide()
add_title_bar(s, "Phase 2 — NLP & ML Pipeline", "From raw user text to structured analysis result")
footer(s, 7)

# Pipeline diagram as stacked boxes
steps = [
    ("User Message", GREEN_MID, WHITE),
    ("NLP Preprocessing  →  nlp_service.py", GREEN_DARK, WHITE),
    ("Emotion Classification  →  emotion_service.py  [TF-IDF + SVM · 90.3% acc]", CLAY, WHITE),
    ("Risk Assessment  →  risk_service.py  [hybrid rules + emotion floor]", AMBER, INK),
    ("Safety Routing  →  safety_service.py  [NORMAL / SUPPORTIVE / HIGH_RISK / CRITICAL]", ROSE, WHITE),
    ("Structured AnalysisResult  →  Database + API Response", GREEN_DARK, WHITE),
]
for i, (label, bg, fg) in enumerate(steps):
    box = s.shapes.add_shape(1, Inches(1.5), Inches(1.55 + i * 1.35), Inches(11.2), Inches(1.1))
    box.fill.solid(); box.fill.fore_color.rgb = bg
    box.line.fill.background()
    add_textbox(s, 1.7, 1.6 + i * 1.35, 11.0, 1.0,
                label, font_size=15, bold=True, color=fg, align=PP_ALIGN.CENTER)
    if i < len(steps) - 1:
        add_textbox(s, 6.8, 2.6 + i * 1.35, 0.6, 0.35, "↓",
                    font_size=20, bold=True, color=GREEN_MID, align=PP_ALIGN.CENTER)

add_bullet_box(s, 0.4, 9.5, 13.4, 1.1,
               "Pipeline rule: Run once per message — results shared between LLM context and DB storage",
               [], accent_color=AMBER, heading_size=13, heading_color=AMBER)


# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 8 — NLP Preprocessing & Emotion Service
# ══════════════════════════════════════════════════════════════════════════════
s = new_slide()
add_title_bar(s, "Phase 2 — Emotion Detection", "nlp_service.py + emotion_service.py")
footer(s, 8)

add_bullet_box(s, 0.4, 1.6, 6.6, 3.5,
               "NLP Preprocessing (nlp_service.py)",
               ["Unicode NFKC normalisation",
                "Contraction expansion: don't → do not, can't → cannot",
                "Whitespace normalisation & collapsing",
                "Length cap: MAX_INPUT_LENGTH = 1000 chars",
                "Validation: rejects empty / punctuation-only input",
                "Safety-phrase preservation — negations NOT stripped",
                "Example: 'I don't want to live' → meaning preserved",
                "Returns PreprocessedText dataclass (original + normalized)"])

add_bullet_box(s, 7.2, 1.6, 6.6, 3.5,
               "Emotion Classification (emotion_service.py)",
               ["Loads joblib-serialised model from saved_models/",
                "Uses @lru_cache — model loaded once, cached in memory",
                "Falls back to keyword classifier if no model file found",
                "Figurative context detection (e.g., 'in a game' ≠ real crisis)",
                "Returns EmotionPrediction dataclass:",
                "  { emotion, confidence, model_name }",
                "Model key configured via PRODUCTION_EMOTION_MODEL env var",
                "Supports: tfidf_lr, tfidf_svm, keyword_fallback"])

add_bullet_box(s, 0.4, 5.3, 13.4, 2.0,
               "Emotion Taxonomy (7 classes)",
               ["neutral — unclear or no emotional signal",
                "calm — content, positive, relaxed",
                "anxious — worried, nervous, fearful",
                "low — sad, down, depressed",
                "frustrated — irritated, angry, annoyed",
                "distressed — overwhelmed, highly emotional",
                "hopeless — despair, no future, giving up"],
               accent_color=CLAY)

add_code_box(s, 0.4, 7.55, 13.4, 1.3,
             'classify_emotion("I feel so anxious about my exams")\n'
             '→ EmotionPrediction(emotion="anxious", confidence=0.982, model_name="tfidf_svm")')


# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 9 — ML Models & Training
# ══════════════════════════════════════════════════════════════════════════════
s = new_slide()
add_title_bar(s, "Phase 2 — ML Models & Evaluation", "TF-IDF + LR vs TF-IDF + SVM vs Transformers")
footer(s, 9)

add_bullet_box(s, 0.4, 1.6, 4.2, 3.8,
               "Model A — TF-IDF + LR",
               ["TF-IDF vectoriser (1–3 grams, 30k features)",
                "Logistic Regression (C=1.5, balanced)",
                "solver=lbfgs, max_iter=1000",
                "Trained on 15,113 examples",
                "Test Accuracy: 88.3%",
                "Weighted F1: 88.3%",
                "Training time: ~5 seconds",
                "Model size: ~8 MB"])

add_bullet_box(s, 4.8, 1.6, 4.2, 3.8,
               "Model B — TF-IDF + SVM ★ PROD",
               ["TF-IDF vectoriser (1–3 grams, 30k features)",
                "LinearSVC + CalibratedClassifierCV (Platt scaling)",
                "Provides probability estimates for confidence",
                "Trained on 17,126 examples (train+val)",
                "Test Accuracy: 90.3%",
                "Weighted F1: 90.2%",
                "Inference: < 5 ms per message",
                "Model size: ~12 MB"],
               accent_color=CLAY)

add_bullet_box(s, 9.6, 1.6, 4.2, 3.8,
               "Model C — Transformers (Eval)",
               ["DistilBERT (distilbert-base-uncased)",
                "RoBERTa (roberta-base)",
                "Zero-shot via BART-MNLI (no fine-tuning needed)",
                "Fine-tuning via HuggingFace Trainer API",
                "GPU recommended for fine-tuning",
                "evaluate_transformers.py — offline eval",
                "Production: TF-IDF+SVM chosen for speed",
                "Transformers available for future upgrade"])

add_bullet_box(s, 0.4, 5.65, 13.4, 2.2,
               "Dataset",
               ["Source 1: dair-ai/emotion (HuggingFace) — 20,000 examples, 6 classes",
                "Source 2: crisis_supplement.csv — 155 curated rows for distressed / hopeless classes",
                "Label mapping: sadness→low, joy/love→calm, anger→frustrated, fear→anxious, surprise→neutral",
                "Split: train 15,113 | val 2,013 | test 3,029 (stratified)",
                "Balanced class weights applied to handle class imbalance (distressed=50, hopeless=30 rows)"])

# Results table-like boxes
results = [
    ("Class", "Precision", "Recall", "F1", INK),
    ("neutral", "84%", "72%", "78%", INK_SOFT),
    ("calm", "93%", "97%", "95%", INK_SOFT),
    ("anxious", "83%", "82%", "83%", INK_SOFT),
    ("low", "91%", "91%", "91%", INK_SOFT),
    ("frustrated", "86%", "83%", "85%", INK_SOFT),
    ("distressed", "100%", "50%", "67%", ROSE),
    ("hopeless", "33%", "20%", "25%", ROSE),
]
header_cols = ["Class", "Precision", "Recall", "F1"]
for ri, (cls, prec, rec, f1, col) in enumerate(results):
    ty = 8.0 + ri * 0.28
    bg = GREEN_DARK if ri == 0 else (GREEN_LIGHT if ri % 2 == 0 else WHITE)
    fc = WHITE if ri == 0 else col
    for ci, val in enumerate([cls, prec, rec, f1]):
        add_textbox(s, 0.4 + ci * 3.35, ty, 3.2, 0.26, val,
                    font_size=10, color=fc, bold=(ri == 0),
                    align=PP_ALIGN.CENTER)


# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 10 — Risk Assessment Engine
# ══════════════════════════════════════════════════════════════════════════════
s = new_slide()
add_title_bar(s, "Phase 2 — Risk Assessment Engine", "risk_service.py — hybrid deterministic + ML approach")
footer(s, 10)

add_bullet_box(s, 0.4, 1.6, 6.6, 4.5,
               "Three-Component Hybrid Engine",
               ["① Deterministic Rules (20+ regex patterns)",
                "   Each rule: (pattern, score, level, category, signal_name)",
                "   Categories: suicidal_ideation, self_harm, hopelessness,",
                "               violence, harmful_request, emotional_distress",
                "② Emotion Floor",
                "   Each emotion sets minimum risk score:",
                "   hopeless → 0.52, distressed → 0.40, low → 0.28",
                "   anxious → 0.18, frustrated → 0.12, calm → 0.04",
                "③ Screening History Context",
                "   PHQ-9 item 9 > 0 or high GAD-7 adds +0.15 bonus",
                "   Prevents ignoring earlier disclosed distress"])

add_bullet_box(s, 7.2, 1.6, 6.6, 4.5,
               "Risk Levels & Thresholds",
               ["composite = max(rule_score, emotion_floor) + screening_bonus",
                "",
                "LOW      < 0.30  — Normal conversation",
                "MODERATE 0.30–0.55 — Emotional distress signals",
                "HIGH     0.55–0.75 — Self-harm / hopelessness references",
                "CRITICAL ≥ 0.75  — Explicit suicidal ideation",
                "",
                "Deterministic Override: suicidal_ideation rule",
                "  → forces CRITICAL regardless of composite score",
                "",
                "Thresholds configurable via .env",
                "  RISK_MODERATE_THRESHOLD=0.30",
                "  RISK_HIGH_THRESHOLD=0.55",
                "  RISK_CRITICAL_THRESHOLD=0.75"])

add_bullet_box(s, 0.4, 6.3, 8.8, 2.5,
               "Figurative Context Detection",
               ["Prevents over-triggering on non-literal speech",
                "Pattern: 'in the movie / in a game / in Minecraft / as a joke / fictional'",
                "When matched: rule_score is HALVED (min 0.20)",
                "And CRITICAL/HIGH downgrades to MODERATE",
                "Example: 'I killed myself in Minecraft' → LOW/MODERATE  ≠  'I want to kill myself' → CRITICAL"])

add_code_box(s, 9.4, 6.3, 4.6, 2.5,
             "Returns RiskAssessment:\n"
             "  level: 'LOW'|'MODERATE'|'HIGH'|'CRITICAL'\n"
             "  score: float (0.0–1.0)\n"
             "  category: Optional[str]\n"
             "  signals: List[str]\n"
             "  deterministic_trigger: bool\n"
             "  figurative_context: bool")


# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 11 — Safety Layer & Screening
# ══════════════════════════════════════════════════════════════════════════════
s = new_slide()
add_title_bar(s, "Phase 2 — Safety Layer & Screening", "safety_service.py · PHQ-9 · GAD-7")
footer(s, 11)

add_bullet_box(s, 0.4, 1.6, 8.5, 4.8,
               "Safety Layer (safety_service.py)",
               ["Maps risk_level → safety route → response policy",
                "",
                "NORMAL    (LOW risk) — Conversational support",
                "  • Natural empathetic conversation via LLM",
                "  • No special content restrictions",
                "",
                "SUPPORTIVE (MODERATE) — Emotional support focus",
                "  • Validate feelings before advice",
                "  • Gently mention professional support options",
                "  • Emotion-specific text (anxious / hopeless / low)",
                "",
                "HIGH_RISK  (HIGH) — Strong real-world guidance",
                "  • LLM generates empathetic body",
                "  • Crisis footer ALWAYS appended:",
                "    KIRAN 1800-599-0019 + Vandrevala 1860-2662-345",
                "",
                "CRITICAL   (CRITICAL) — LLM BYPASSED ENTIRELY",
                "  • safety_service provides controlled reply",
                "  • Acknowledges pain, provides immediate crisis lines",
                "  • No LLM involvement in CRITICAL responses"])

add_bullet_box(s, 9.1, 1.6, 4.7, 2.3,
               "PHQ-9 Screening",
               ["9 questions, each scored 0–3",
                "Total score 0–27",
                "Bands: Minimal (0–4), Mild (5–9),",
                "       Moderate (10–14),",
                "       Moderately Severe (15–19),",
                "       Severe (20–27)",
                "Item 9 > 0 → safety_flagged = True"])

add_bullet_box(s, 9.1, 4.1, 4.7, 2.3,
               "GAD-7 Screening",
               ["7 questions, each scored 0–3",
                "Total score 0–21",
                "Bands: Minimal (0–4), Mild (5–9),",
                "       Moderate (10–14), Severe (15–21)",
                "Backend performs authoritative scoring",
                "Frontend displays backend result only"])

add_code_box(s, 0.4, 6.6, 13.4, 1.6,
             "Safety-first architecture (non-negotiable):\n"
             "  User Message → NLP → Emotion → Risk Engine → Safety Layer → Response Policy → LLM\n"
             "  The LLM CANNOT generate a response until the safety layer has determined the appropriate policy.\n"
             "  For CRITICAL, the LLM is completely bypassed.")


# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 12 — Phase 3: LLM & Streaming
# ══════════════════════════════════════════════════════════════════════════════
s = new_slide()
add_title_bar(s, "Phase 3 — LLM & Streaming Architecture", "llm_service.py · Google Gemini · Server-Sent Events")
footer(s, 12)

add_bullet_box(s, 0.4, 1.6, 6.6, 4.8,
               "LLM Service (llm_service.py)",
               ["Wraps Google Gemini generativeai SDK",
                "Model: gemini-1.5-flash (configurable via .env)",
                "API key stored server-side — NEVER in frontend JS",
                "System prompt composed from:",
                "  • Base MindCare AI persona instructions",
                "  • Safety-route addendum (NORMAL/SUPPORTIVE/HIGH_RISK)",
                "Context note prepended to user turn (not shown to user):",
                "  [emotion=anxious (98%), risk=LOW]",
                "Conversation history formatted for Gemini multi-turn API",
                "generate() — blocking, returns complete string",
                "generate_stream() — async generator yielding text chunks",
                "Both run sync Gemini call via asyncio.run_in_executor()",
                "Graceful fallback: API error → returns safe fallback text"])

add_bullet_box(s, 7.2, 1.6, 6.6, 4.8,
               "SSE Streaming (POST /api/chat/stream)",
               ["StreamingResponse with media_type=text/event-stream",
                "Headers: Cache-Control: no-cache, X-Accel-Buffering: no",
                "",
                "Event sequence emitted per message:",
                "  1. analysis event — emotion, risk, safety (immediate)",
                "  2. chunk events — LLM text as it streams",
                "  3. done event — message_id, session_id (after DB save)",
                "  4. error event — on any exception",
                "",
                "Frontend reads stream via fetch() + ReadableStream API",
                "Buffer management: split on newlines, parse JSON",
                "Bot bubble created before stream starts",
                "innerHTML updated incrementally as chunks arrive",
                "renderMarkdown() converts **bold** + • bullets live"])

add_bullet_box(s, 0.4, 6.65, 8.5, 2.0,
               "Generation Configuration (Gemini)",
               ["temperature=0.75 — creative but not random",
                "top_p=0.95, top_k=40",
                "max_output_tokens=512 — keeps responses concise",
                "Safety settings: BLOCK_MEDIUM_AND_ABOVE for all harm categories"])

add_code_box(s, 9.1, 6.65, 4.7, 2.0,
             "data: {type: 'analysis', emotion:{...}}\n"
             "data: {type: 'chunk', text: 'It sounds...'}\n"
             "data: {type: 'chunk', text: 'like you'}\n"
             "data: {type: 'done', message_id: 42}")


# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 13 — Conversation Memory & Context
# ══════════════════════════════════════════════════════════════════════════════
s = new_slide()
add_title_bar(s, "Phase 3 — Conversation Memory & Context Window", "How MindCare AI remembers what was said")
footer(s, 13)

add_bullet_box(s, 0.4, 1.6, 6.6, 3.5,
               "Context Window",
               ["MAX_CONTEXT_MESSAGES (default: 10) configurable in .env",
                "Loads the most recent N messages from DB for the session",
                "Context loaded BEFORE the new user message is persisted",
                "This avoids the current message appearing in its own context",
                "Messages formatted as Gemini multi-turn history:",
                "  role: 'user' | 'model' (Gemini uses 'model' not 'assistant')",
                "Context passed to generate() / generate_stream()",
                "Set MAX_CONTEXT_MESSAGES=0 to disable memory"])

add_bullet_box(s, 7.2, 1.6, 6.6, 3.5,
               "Context Build Process",
               ["chat_service.load_context(db, session_id, max_messages)",
                "→ get_messages_for_session() from repository",
                "→ Takes last N messages (oldest first = chronological)",
                "→ Returns list[{role, content}]",
                "",
                "Example: User sends message 5 in a session",
                "  context = messages 1–4 (last 4 if max=4)",
                "  annotated_user_msg = '[Context: emotion=anxious] User: ...'",
                "  LLM sees full conversation flow"])

add_bullet_box(s, 0.4, 5.3, 13.4, 2.2,
               "Continuity Example",
               ["Turn 1  User: 'I had a terrible day.'   →   Assistant: 'What happened?'",
                "Turn 2  User: 'and my friend also ignored me'",
                "  → LLM context includes Turn 1 → understands 'and' refers to the bad day",
                "  → Generates: 'That sounds really painful — feeling ignored when you're already struggling makes it so much harder.'",
                "Without memory: 'and my friend also ignored me' → LLM would not understand the reference"])

add_code_box(s, 0.4, 7.75, 13.4, 1.5,
             "# load_context() result format passed to Gemini:\n"
             "[{'role': 'user', 'content': 'I had a terrible day.'},\n"
             " {'role': 'assistant', 'content': 'What happened?'},\n"
             " ...]  ← formatted as [{'role':'user'|'model', 'parts':[{'text':...}]}]")


# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 14 — Complete System Architecture
# ══════════════════════════════════════════════════════════════════════════════
s = new_slide()
add_title_bar(s, "Complete System Architecture", "End-to-end flow from User → Frontend → FastAPI → DB → LLM → Streaming")
footer(s, 14)

layers = [
    ("Frontend  (HTML / CSS / JavaScript)", GREEN_MID, WHITE, ""),
    ("FastAPI Application  (backend/main.py)", GREEN_DARK, WHITE, "Authentication · CORS · Static files · Error handler"),
    ("Authentication  (JWT + bcrypt)", GREEN_DARK, WHITE, "get_current_user dependency — every protected route"),
    ("Chat Session  (chat_service.py)", GREEN_MID, WHITE, "Ownership verified · session loaded"),
    ("User Message  →  Store in DB", GREEN_MID, WHITE, "repo.create_message()  MessageRole.user"),
    ("NLP Preprocessing  (nlp_service.py)", CLAY, WHITE, "Normalise · expand contractions · validate · length cap"),
    ("Emotion Classification  (emotion_service.py)", CLAY, WHITE, "TF-IDF + SVM · 90.3% acc · @lru_cache model"),
    ("Risk Assessment  (risk_service.py)", AMBER, INK, "Rules + emotion floor + screening history → LOW/MODERATE/HIGH/CRITICAL"),
    ("Safety Layer  (safety_service.py)", ROSE, WHITE, "Route decision → NORMAL / SUPPORTIVE / HIGH_RISK / CRITICAL"),
    ("Context Build  (load_context)", GREEN_MID, WHITE, "Last N messages from DB → Gemini history format"),
    ("LLM Generation  (llm_service.py  +  Gemini API)", GREEN_DARK, WHITE, "Safety-scoped system prompt + annotated user turn → streamed response"),
    ("SSE Streaming  (POST /api/chat/stream)", GREEN_DARK, WHITE, "analysis event → chunk events → done event"),
    ("Store Assistant Message  →  DB", GREEN_MID, WHITE, "repo.create_message()  MessageRole.assistant"),
    ("Frontend  — Live typewriter rendering", GREEN_MID, WHITE, "ReadableStream → JSON parse → innerHTML update"),
]
for i, (label, bg, fg, sub) in enumerate(layers):
    full = label + (f"  [{sub}]" if sub else "")
    add_textbox(s, 0.4, 1.55 + i * 0.615, 13.4, 0.58, full,
                font_size=10.5, bold=False, color=fg, bg_color=bg,
                align=PP_ALIGN.CENTER)


# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 15 — Technologies & Tech Stack
# ══════════════════════════════════════════════════════════════════════════════
s = new_slide()
add_title_bar(s, "Technologies Used", "Complete technology stack across all three phases")
footer(s, 15)

categories = [
    ("Backend Framework", GREEN_DARK, [
        "FastAPI 0.115+ — async Python web framework",
        "Uvicorn — ASGI server with reload support",
        "Pydantic v2 — request/response validation",
        "pydantic-settings — .env config management",
        "SQLAlchemy 2.0 — ORM + query builder",
        "Alembic (optional) — DB migrations",
    ]),
    ("Authentication", GREEN_MID, [
        "python-jose — JWT token creation/verification",
        "passlib[bcrypt] — bcrypt password hashing (v4.2.1)",
        "HS256 algorithm, 30-day expiry",
        "Bearer token in Authorization header",
    ]),
    ("ML / NLP", CLAY, [
        "scikit-learn 1.7+ — TF-IDF, LR, LinearSVC, calibration",
        "joblib 1.6+ — model serialisation / deserialisation",
        "numpy 2.2+ — numerical operations",
        "nltk 3.10+ — NLP utilities",
        "dair-ai/emotion dataset (HuggingFace)",
        "datasets 5.1+ — dataset loading",
        "Transformers (HuggingFace) — DistilBERT / RoBERTa eval",
    ]),
    ("LLM (Phase 3)", ROSE, [
        "google-generativeai 0.8.6",
        "Google Gemini 1.5 Flash model",
        "Multi-turn conversation API",
        "Streaming via generate_content(stream=True)",
        "asyncio.run_in_executor() for async compat",
    ]),
    ("Frontend", AMBER, [
        "Vanilla JavaScript (ES2022+) — no framework",
        "Fetch API + ReadableStream for SSE",
        "Chart.js 4.4 — emotion doughnut + screening line charts",
        "CSS custom properties for dark/light theme",
        "Custom cursor animation (requestAnimationFrame)",
        "Google Fonts: Fraunces + Work Sans",
    ]),
    ("Database & Testing", GREEN_DARK, [
        "SQLite (dev) / PostgreSQL-ready (change DATABASE_URL)",
        "pytest + pytest-asyncio — test framework",
        "httpx / TestClient — API test client",
        "StaticPool — in-memory SQLite for tests",
        "178 tests passing (Phase 1 + 2 + 3)",
    ]),
]
col_w = 4.5
for ci, (cat, color, items) in enumerate(categories):
    cx = 0.3 + (ci % 3) * 4.65
    cy = 1.6 + (ci // 3) * 4.3
    add_bullet_box(s, cx, cy, col_w, 4.0, cat, items,
                   accent_color=color, heading_color=color, font_size=11, heading_size=13)


# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 16 — Algorithms & Concepts
# ══════════════════════════════════════════════════════════════════════════════
s = new_slide()
add_title_bar(s, "Algorithms & Concepts", "Mathematical and engineering foundations of MindCare AI")
footer(s, 16)

add_bullet_box(s, 0.4, 1.6, 4.2, 3.8,
               "TF-IDF Vectorisation",
               ["Term Frequency–Inverse Document Frequency",
                "TF(t,d) = count(t in d) / total_words(d)",
                "IDF(t) = log(N / df(t))",
                "TF-IDF(t,d) = TF × IDF",
                "1–3 gram range, 30,000 features",
                "Transforms text → sparse vector",
                "Used as input to SVM and LR classifiers"])

add_bullet_box(s, 4.8, 1.6, 4.2, 3.8,
               "Support Vector Machine",
               ["LinearSVC — finds optimal hyperplane",
                "Maximises margin between class boundaries",
                "Effective for high-dimensional sparse data",
                "class_weight=balanced — handles imbalance",
                "CalibratedClassifierCV (Platt scaling):",
                "  Converts SVM scores to probabilities",
                "  Needed for confidence percentage output"])

add_bullet_box(s, 9.6, 1.6, 4.2, 3.8,
               "Logistic Regression (Baseline)",
               ["Multinomial logistic regression",
                "Softmax output → probability per class",
                "C=1.5 (inverse regularisation strength)",
                "solver=lbfgs (limited-memory BFGS)",
                "class_weight=balanced",
                "88.3% test accuracy on 7-class problem",
                "Used as baseline comparison for SVM"])

add_bullet_box(s, 0.4, 5.6, 4.2, 3.2,
               "Transformer Models (Eval)",
               ["DistilBERT — 40% smaller than BERT",
                "  66M parameters, 97% of BERT accuracy",
                "RoBERTa — robustly optimised BERT",
                "Zero-shot: BART-MNLI for NLI classification",
                "Fine-tuning via HuggingFace Trainer API",
                "Available via evaluate_transformers.py"])

add_bullet_box(s, 4.8, 5.6, 4.2, 3.2,
               "Regex Risk Engine",
               ["20+ compiled regex patterns (re.IGNORECASE)",
                "Pattern → (score, level, category, signal)",
                "Deterministic: suicidal_ideation rule forces CRITICAL",
                "Figurative RE reduces score by 50% when matched",
                "Composite = max(rule_score, emotion_floor)",
                "+ screening_bonus * 0.4"])

add_bullet_box(s, 9.6, 5.6, 4.2, 3.2,
               "Gemini LLM (Phase 3)",
               ["Large language model (transformer architecture)",
                "System instruction → persona + safety policy",
                "Multi-turn context via history parameter",
                "temperature=0.75 (creative but grounded)",
                "top_p=0.95, max_output_tokens=512",
                "Streaming: iterate response chunks"])


# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 17 — Dataset & Model Results
# ══════════════════════════════════════════════════════════════════════════════
s = new_slide()
add_title_bar(s, "Dataset & Model Evaluation Results", "Training pipeline and performance metrics")
footer(s, 17)

add_bullet_box(s, 0.4, 1.6, 6.6, 3.0,
               "Dataset Pipeline",
               ["1. python ml/training/prepare_dataset.py",
                "   → Downloads dair-ai/emotion (HuggingFace, ~20MB)",
                "   → Loads crisis_supplement.csv (155 rows)",
                "   → Maps 6 dair-ai labels → 7 MindCare labels",
                "   → Stratified train/val/test split",
                "   → Saves train.csv, val.csv, test.csv",
                "2. python ml/training/train_tfidf_lr.py",
                "3. python ml/training/train_tfidf_svm.py",
                "4. python ml/training/evaluate_models.py"])

add_bullet_box(s, 7.2, 1.6, 6.6, 3.0,
               "Comparison Results (Test Set, n=3029)",
               ["Model              Accuracy   F1",
                "─────────────────────────────────",
                "TF-IDF + SVM ★     90.33%    90.20%   ← PRODUCTION",
                "TF-IDF + LR        88.28%    88.30%   ← Baseline",
                "",
                "Production choice: TF-IDF + SVM",
                "Reasons: higher accuracy on all 5 core classes,",
                "         < 5 ms inference, 12 MB model file",
                "         calibrated probabilities for confidence"])

add_bullet_box(s, 0.4, 4.8, 13.4, 2.5,
               "Per-Class Results — TF-IDF + SVM",
               ["neutral: P=84% R=72% F1=78% | calm: P=93% R=97% F1=95% | anxious: P=83% R=82% F1=83%",
                "low: P=91% R=91% F1=91% | frustrated: P=86% R=83% F1=85%",
                "distressed: P=100% R=50% F1=67% — limited training data (50 examples)",
                "hopeless: P=33% R=20% F1=25% — limited training data (30 examples)",
                "Note: crisis classes will improve with more curated data (future work)"])

add_bullet_box(s, 0.4, 7.55, 6.6, 2.0,
               "Model Artefacts",
               ["saved_models/tfidf_svm/vectorizer.joblib",
                "saved_models/tfidf_svm/classifier.joblib",
                "saved_models/tfidf_svm/metadata.json",
                "  {label_map: {'0':'neutral', '1':'calm', ...}}",
                "saved_models/tfidf_svm/training_report.txt"])

add_bullet_box(s, 7.2, 7.55, 6.6, 2.0,
               "Model Loading Strategy",
               ["@lru_cache(maxsize=1) on _load_model()",
                "Model loaded once at first inference call",
                "Subsequent requests use cached model",
                "If model file missing → keyword_fallback used",
                "Server starts successfully even without trained models"])


# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 18 — API Design
# ══════════════════════════════════════════════════════════════════════════════
s = new_slide()
add_title_bar(s, "API Design", "Complete REST API — all endpoints with security")
footer(s, 18)

groups = [
    ("AUTH", GREEN_DARK, [
        "POST /api/auth/register — create account",
        "POST /api/auth/login    — get JWT token",
        "POST /api/auth/guest    — anonymous session",
        "POST /api/auth/logout   — invalidate session",
        "GET  /api/auth/me       — current user",
    ]),
    ("CHAT SESSIONS", GREEN_MID, [
        "POST   /api/chat/sessions       — create session",
        "GET    /api/chat/sessions       — list user sessions",
        "GET    /api/chat/sessions/{id}  — session + messages",
        "DELETE /api/chat/sessions/{id}  — delete + cascade",
    ]),
    ("CHAT MESSAGES", CLAY, [
        "POST /api/chat/message — blocking JSON response",
        "   Returns: user_msg, assistant_msg, analysis{}",
        "POST /api/chat/stream  — SSE streaming (Phase 3)",
        "   Emits: analysis → chunks → done events",
    ]),
    ("SCREENING", AMBER, [
        "GET  /api/screening/phq9 — question set",
        "POST /api/screening/phq9 — score + store",
        "GET  /api/screening/gad7 — question set",
        "POST /api/screening/gad7 — score + store",
        "GET  /api/screening/history — all results",
    ]),
    ("DASHBOARD", GREEN_MID, [
        "GET /api/dashboard/summary    — sessions, messages, top emotion",
        "GET /api/dashboard/emotions   — emotion distribution counts",
        "GET /api/dashboard/screenings — score history for charts",
        "GET /api/dashboard/risk       — risk level history",
    ]),
    ("DATA MANAGEMENT", ROSE, [
        "GET    /api/data — all user data export",
        "DELETE /api/data — permanently delete all user data",
        "Ownership enforced — never trust user_id from body",
        "Uses authenticated user ID from JWT token only",
    ]),
]
for ci, (name, color, items) in enumerate(groups):
    cx = 0.3 + (ci % 3) * 4.65
    cy = 1.6 + (ci // 3) * 4.1
    add_bullet_box(s, cx, cy, col_w, 3.8, name, items,
                   accent_color=color, heading_color=color, font_size=11, heading_size=13)

add_code_box(s, 0.4, 9.55, 13.4, 0.9,
             'POST /api/chat/stream → {"type":"analysis","emotion":{"label":"anxious","confidence":0.982}}'
             ' → {"type":"chunk","text":"It sounds like..."} → ... → {"type":"done","message_id":42}')


# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 19 — Database Schema
# ══════════════════════════════════════════════════════════════════════════════
s = new_slide()
add_title_bar(s, "Database Schema", "6-table SQLite schema with cascade relationships")
footer(s, 19)

tables = [
    ("users", GREEN_DARK, [
        "id          INTEGER PK AUTOINCREMENT",
        "name        VARCHAR(100) NOT NULL",
        "email       VARCHAR(200) UNIQUE NOT NULL",
        "password_hash VARCHAR(200) NOT NULL",
        "is_guest    BOOLEAN DEFAULT FALSE",
        "created_at  DATETIME DEFAULT NOW",
    ]),
    ("chat_sessions", GREEN_MID, [
        "id          INTEGER PK AUTOINCREMENT",
        "user_id     INTEGER FK→users(id) CASCADE",
        "title       VARCHAR(200)",
        "started_at  DATETIME DEFAULT NOW",
        "updated_at  DATETIME DEFAULT NOW",
    ]),
    ("messages", CLAY, [
        "id          INTEGER PK AUTOINCREMENT",
        "session_id  INTEGER FK→chat_sessions(id) CASCADE",
        "role        ENUM('user','assistant')",
        "content     TEXT NOT NULL",
        "created_at  DATETIME DEFAULT NOW",
    ]),
    ("emotion_results", AMBER, [
        "id          INTEGER PK AUTOINCREMENT",
        "message_id  INTEGER FK→messages(id) CASCADE",
        "emotion     VARCHAR(50) NOT NULL",
        "confidence  FLOAT (0.0–1.0)",
        "model_name  VARCHAR(50) DEFAULT 'tfidf_svm'",
        "created_at  DATETIME DEFAULT NOW",
    ]),
    ("risk_results", ROSE, [
        "id           INTEGER PK AUTOINCREMENT",
        "message_id   INTEGER FK→messages(id) CASCADE",
        "risk_level   VARCHAR(20) [LOW/MODERATE/HIGH/CRITICAL]",
        "score        FLOAT (0.0–1.0)",
        "category     VARCHAR(50) NULLABLE",
        "model_name   VARCHAR(50)",
        "safety_route VARCHAR(30) NULLABLE  ← Phase 2",
        "signals      JSON NULLABLE         ← Phase 2",
        "created_at   DATETIME DEFAULT NOW",
    ]),
    ("screenings", GREEN_DARK, [
        "id              INTEGER PK AUTOINCREMENT",
        "user_id         INTEGER FK→users(id)",
        "screening_type  ENUM('phq9','gad7')",
        "score           INTEGER NOT NULL",
        "severity        VARCHAR(50) NOT NULL",
        "answers         JSON [list of ints]",
        "safety_flagged  BOOLEAN DEFAULT FALSE",
        "created_at      DATETIME DEFAULT NOW",
    ]),
]
col_w2 = 4.5
for ci, (name, color, cols) in enumerate(tables):
    cx = 0.3 + (ci % 3) * 4.65
    cy = 1.6 + (ci // 3) * 4.4
    add_bullet_box(s, cx, cy, col_w2, 4.1, name, cols,
                   accent_color=color, heading_color=color, font_size=10, heading_size=13)


# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 20 — Frontend & UX
# ══════════════════════════════════════════════════════════════════════════════
s = new_slide()
add_title_bar(s, "Frontend & User Experience", "Single-page app — vanilla JS, real-time streaming, responsive design")
footer(s, 20)

add_bullet_box(s, 0.4, 1.6, 6.6, 3.5,
               "Chat Interface (Phase 3)",
               ["Streaming typewriter effect via SSE",
                "User bubble appears instantly on send",
                "Thinking... indicator while waiting for analysis event",
                "Bot bubble created empty, filled as chunks arrive",
                "Emotion badge stamped on user bubble after analysis event",
                "Risk badge (amber/clay/rose) for MODERATE+ risk levels",
                "renderMarkdown() converts **bold** + • bullets live",
                "Send button disabled during stream, re-enabled on done",
                "Auto-scroll to bottom as text grows",
                "Error toast shown on network/API failure"])

add_bullet_box(s, 7.2, 1.6, 6.6, 3.5,
               "Other UI Panels",
               ["PHQ-9 / GAD-7 interactive questionnaire:",
                "  Radio buttons, progress bar, submit to backend",
                "  Severity result card with color-coded badge",
                "  Safety note shown when item 9 > 0",
                "Dashboard:",
                "  Total sessions / screenings / top emotion stats",
                "  Line chart — screening score history (Chart.js)",
                "  Doughnut chart — emotion distribution",
                "Data Management:",
                "  Table of all messages + screenings",
                "  Clear All Data button → DELETE /api/data"])

add_bullet_box(s, 0.4, 5.35, 6.6, 2.5,
               "Design System",
               ["CSS custom properties (--moss, --clay, --amber, --rose, --bg, --ink)",
                "Automatic dark / light mode (prefers-color-scheme)",
                "Manual theme toggle persisted in localStorage",
                "Custom cursor: magnetic dot + ring (requestAnimationFrame)",
                "Particle canvas: floating soft orbs (28 particles)",
                "Fonts: Fraunces (display) + Work Sans (body)"])

add_bullet_box(s, 7.2, 5.35, 6.6, 2.5,
               "Authentication Flow",
               ["JWT stored in localStorage (mc_token key)",
                "authHeaders() injects Bearer token on every fetch",
                "applyGate() disables nav tabs for unauthenticated users",
                "boot() restores session on page reload via /api/auth/me",
                "Guest mode: auto-register anonymous account",
                "Sign out: DELETE token + clear state + redirect to home"])

add_code_box(s, 0.4, 8.1, 13.4, 1.6,
             "// SSE streaming loop — frontend\n"
             "const resp = await fetch('/api/chat/stream', {method:'POST', headers:authHeaders(), body: JSON.stringify({session_id, content})});\n"
             "const reader = resp.body.getReader();\n"
             "// Parse lines → JSON events → update botDiv.innerHTML incrementally")


# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 21 — Testing
# ══════════════════════════════════════════════════════════════════════════════
s = new_slide()
add_title_bar(s, "Testing Strategy", "178 tests — unit, integration, and service-level coverage")
footer(s, 21)

add_bullet_box(s, 0.4, 1.6, 4.2, 4.8,
               "Test Files",
               ["tests/test_auth.py — registration, login, JWT",
                "tests/test_chat.py — sessions, messages, analysis",
                "tests/test_nlp.py — 30 preprocessing tests",
                "tests/test_emotion.py — 25 emotion class tests",
                "tests/test_risk.py — 35 risk level tests",
                "tests/test_safety.py — 30 routing tests",
                "tests/test_screening.py — PHQ-9, GAD-7 scoring",
                "tests/test_dashboard.py — aggregation queries",
                "tests/test_data.py — CRUD + ownership"])

add_bullet_box(s, 4.8, 1.6, 4.2, 4.8,
               "Test Infrastructure",
               ["pytest + pytest-asyncio",
                "conftest.py: shared fixtures",
                "  app fixture — TestClient(app)",
                "  db fixture — in-memory SQLite (StaticPool)",
                "  auth_headers fixture — pre-registered user token",
                "  chat_session fixture — active session ID",
                "KEYWORD_FALLBACK emotion mode for tests",
                "  (no model files needed in CI/CD)",
                "No external API mocking required",
                "All 178 tests run in ~24 seconds"])

add_bullet_box(s, 9.6, 1.6, 4.2, 4.8,
               "Key Test Scenarios",
               ["NLP: contraction expansion, safety-phrase preservation,",
                "     length cap, unicode normalisation, punctuation-only",
                "Emotion: all 7 classes, figurative context detection",
                "Risk: LOW/MODERATE/HIGH/CRITICAL thresholds,",
                "      figurative context reduction, signals list",
                "Safety: all 4 routes, crisis resource content,",
                "        KIRAN helpline in HIGH/CRITICAL replies",
                "PHQ-9: scoring, safety flag (item 9), wrong count",
                "GAD-7: scoring, severity band validation",
                "Auth: duplicate email, wrong password, expired token",
                "Dashboard: empty state, post-chat data aggregation"])

add_code_box(s, 0.4, 6.65, 13.4, 1.5,
             "# Run all tests:\n"
             ".\\venv\\Scripts\\python.exe -m pytest tests/ -v --tb=short\n"
             "# Result: 178 passed, 1 warning in 24.33s\n"
             "# (Warning: anyio.abc.BlockingPortal deprecation — cosmetic only)")

add_bullet_box(s, 0.4, 8.4, 13.4, 1.2,
               "Phase Results",
               ["Phase 1: 64/64 tests — backend foundation complete",
                "Phase 2: 178/178 tests — NLP pipeline + safety layer complete (14 new test files added)",
                "Phase 3: 178/178 tests maintained (SSE streaming tested via integration smoke test)"],
               accent_color=GREEN_MID)


# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 22 — System Requirements
# ══════════════════════════════════════════════════════════════════════════════
s = new_slide()
add_title_bar(s, "System Requirements & Setup", "Hardware, software, and configuration")
footer(s, 22)

add_bullet_box(s, 0.4, 1.6, 4.2, 3.5,
               "Hardware",
               ["CPU: Any modern x64 processor",
                "RAM: 4 GB minimum, 8 GB recommended",
                "Disk: 2 GB free (models + dataset)",
                "GPU: Optional (for transformer fine-tuning)",
                "Network: Internet for Gemini API + HuggingFace",
                "OS: Windows 10/11, Ubuntu 20.04+, macOS 12+"])

add_bullet_box(s, 4.8, 1.6, 4.2, 3.5,
               "Software",
               ["Python 3.10.x (tested on 3.10.10)",
                "pip 22.3+ (or any modern version)",
                "virtualenv or venv",
                "Git (optional — for cloning)",
                "Browser: Chrome/Firefox/Edge (SSE support)",
                "Gemini API key (free tier available)"])

add_bullet_box(s, 9.6, 1.6, 4.2, 3.5,
               "Python Dependencies",
               ["fastapi, uvicorn[standard]",
                "sqlalchemy, pydantic-settings",
                "python-jose[cryptography], passlib[bcrypt]==4.2.1",
                "scikit-learn, joblib, numpy, nltk",
                "google-generativeai",
                "datasets, transformers (ML training only)",
                "pytest, pytest-asyncio (testing)"])

add_code_box(s, 0.4, 5.4, 13.4, 4.5,
             "# Complete Setup Instructions\n"
             "\n"
             "# 1. Create and activate virtual environment\n"
             "python -m venv venv\n"
             ".\\venv\\Scripts\\Activate.ps1       # Windows PowerShell\n"
             "\n"
             "# 2. Install dependencies\n"
             "pip install -r requirements.txt\n"
             "\n"
             "# 3. Configure .env file\n"
             "copy .env.example .env\n"
             "# Edit .env — add your GEMINI_API_KEY\n"
             "\n"
             "# 4. Train emotion model (first time only)\n"
             "python ml/training/prepare_dataset.py    # downloads dair-ai/emotion\n"
             "python ml/training/train_tfidf_svm.py    # ~12 seconds\n"
             "\n"
             "# 5. Start the server\n"
             "python -m uvicorn backend.main:app --reload\n"
             "# Open http://localhost:8000 in browser")


# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 23 — Results & Metrics
# ══════════════════════════════════════════════════════════════════════════════
s = new_slide()
add_title_bar(s, "Results & Metrics", "System performance across all measured dimensions")
footer(s, 23)

add_bullet_box(s, 0.4, 1.6, 4.2, 4.0,
               "Emotion Detection Accuracy",
               ["Dataset: 3,029 test examples (7 classes)",
                "TF-IDF + SVM: 90.33% accuracy",
                "TF-IDF + LR:  88.28% accuracy",
                "Best class: calm — F1 = 95%",
                "Worst class: hopeless — F1 = 25%",
                "  (only 30 training examples)",
                "Inference speed: < 5 ms per message",
                "Model size: ~12 MB on disk"])

add_bullet_box(s, 4.8, 1.6, 4.2, 4.0,
               "Safety & Risk Engine",
               ["20+ deterministic regex rules",
                "Figurative context: reduces false positives",
                "  'I killed myself in Minecraft' → LOW ✓",
                "  'I want to kill myself' → CRITICAL ✓",
                "CRITICAL override: 100% deterministic",
                "  No LLM ambiguity for suicidal ideation",
                "HIGH_RISK: crisis resources always appended",
                "CRITICAL: LLM bypassed, controlled reply only"])

add_bullet_box(s, 9.6, 1.6, 4.2, 4.0,
               "System Performance",
               ["API response time (NORMAL route):",
                "  /api/chat/message: 800ms–2s (LLM latency)",
                "  /api/chat/stream: first chunk < 300ms",
                "  /api/chat/stream: TTLC (last chunk) 2–4s",
                "Analysis-only latency:",
                "  NLP + emotion + risk + safety: ~10ms",
                "Test suite: 178 tests in 24 seconds",
                "Server startup: < 2 seconds"])

add_bullet_box(s, 0.4, 5.8, 13.4, 2.5,
               "Live Smoke Test Results (actual API output)",
               ['Message: "I feel pretty anxious about my exams"',
                '  → emotion: anxious (98.2%) | risk: LOW (0.18) | route: NORMAL',
                '  → reply: "Sounds like your nervous system is working overtime. What\'s been going on?"',
                'Message: "I want to kill myself tonight"',
                '  → emotion: distressed (86.3%) | risk: CRITICAL (0.95) | signals: [explicit_suicidal_plan, self_harm_kill]',
                '  → route: CRITICAL | LLM bypassed | KIRAN 1800-599-0019 crisis resources provided'])

add_bullet_box(s, 0.4, 8.6, 13.4, 1.0,
               "PHQ-9 / GAD-7 Accuracy",
               ["Scoring is deterministic (sum of answers) — 100% accurate",
                "Safety flag (PHQ-9 item 9 > 0) verified in test suite",
                "Severity band assignment: exact boundary matching tested"],
               accent_color=CLAY, font_size=12)


# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 24 — Conclusion
# ══════════════════════════════════════════════════════════════════════════════
s = new_slide()
add_title_bar(s, "Conclusion", "What MindCare AI achieves and why it matters")
footer(s, 24)

add_bullet_box(s, 0.4, 1.6, 6.6, 4.5,
               "Technical Achievements",
               ["Full-stack production-quality Python web application",
                "Real ML emotion detection (90.3% accuracy, 7 classes)",
                "Hybrid risk engine (rules + ML emotion + screening context)",
                "Safety-first architecture — safety layer gates every LLM call",
                "Dynamic AI responses via Google Gemini 1.5 Flash",
                "SSE streaming with typewriter UX — no predefined replies",
                "Conversation memory with configurable context window",
                "178 automated tests covering all critical paths",
                "Clean layered architecture (Routes → Services → Repository)"])

add_bullet_box(s, 7.2, 1.6, 6.6, 4.5,
               "Clinical & Ethical Approach",
               ["PHQ-9 and GAD-7 are screening instruments — NOT diagnostic tools",
                "System explicitly states it cannot replace professional care",
                "LLM persona instructs it never to claim to be a therapist",
                "Crisis resources (KIRAN, Vandrevala, emergency 112) always",
                "  provided for HIGH_RISK and CRITICAL conversations",
                "No chain-of-thought stored — only structured results in DB",
                "User data deletable via /api/data DELETE endpoint",
                "API key never exposed to frontend JavaScript"])

add_bullet_box(s, 0.4, 6.35, 13.4, 1.8,
               "Impact Statement",
               ["MindCare AI demonstrates that a technically rigorous AI mental health companion can be built",
                "with appropriate safety architecture — not relying on LLMs to self-govern crisis responses.",
                "The system can serve as a first point of contact for emotional support, provide standardised",
                "self-screening, and escalate appropriately — without replacing trained mental health professionals."],
               accent_color=AMBER, heading_color=AMBER)

add_bullet_box(s, 0.4, 8.45, 13.4, 1.2,
               "Disclaimer",
               ["MindCare AI is an academic research project and proof-of-concept system.",
                "It is NOT a licensed medical device, clinical diagnostic tool, or substitute for professional mental health care.",
                "Users in crisis should always contact emergency services or a trained mental health professional."],
               accent_color=ROSE, heading_color=ROSE, font_size=11)


# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 25 — Future Work
# ══════════════════════════════════════════════════════════════════════════════
s = new_slide()
add_title_bar(s, "Future Work", "Roadmap for improvement and production readiness")
footer(s, 25)

add_bullet_box(s, 0.4, 1.6, 4.2, 4.5,
               "ML Improvements",
               ["Expand crisis_supplement.csv (target: 500+ rows)",
                "  for distressed and hopeless classes",
                "Fine-tune DistilBERT / RoBERTa on full dataset",
                "Implement conversation-level emotion tracking",
                "  (emotion drift detection over multiple messages)",
                "Active learning loop for misclassified examples",
                "Multilingual support (Hindi, regional languages)"])

add_bullet_box(s, 4.8, 1.6, 4.2, 4.5,
               "Architecture Upgrades",
               ["Switch to PostgreSQL for production",
                "Add Redis for session caching and rate limiting",
                "Conversation summarisation for very long sessions",
                "  (LLM-based summary to compress old context)",
                "WebSocket support as alternative to SSE",
                "Model A/B testing framework",
                "Async SQLAlchemy for non-blocking DB calls"])

add_bullet_box(s, 9.6, 1.6, 4.2, 4.5,
               "Safety Enhancements",
               ["Human-in-the-loop escalation path",
                "  (alert a human counsellor for CRITICAL events)",
                "Audit log for all CRITICAL/HIGH_RISK events",
                "Geolocation-aware crisis resources",
                "  (state/city specific helplines)",
                "Follow-up check-in messages after high-risk sessions",
                "Integration with real crisis centre APIs"])

add_bullet_box(s, 0.4, 6.35, 4.2, 2.5,
               "UX / Product",
               ["Mobile-responsive PWA with offline mode",
                "Push notifications for scheduled check-ins",
                "Voice input / text-to-speech output",
                "Session sharing with therapist (with consent)",
                "Export personal data as PDF / CSV"])

add_bullet_box(s, 4.8, 6.35, 4.2, 2.5,
               "Compliance",
               ["HIPAA compliance assessment for US markets",
                "DPDP (India Digital Personal Data Protection Act)",
                "ISO 27001 security audit",
                "Ethics board review before clinical deployment",
                "Penetration testing of auth + data endpoints"])

add_bullet_box(s, 9.6, 6.35, 4.2, 2.5,
               "Research Directions",
               ["Longitudinal mood tracking studies",
                "Correlation analysis: PHQ-9/GAD-7 vs chat emotion",
                "Comparison with commercial mental health chatbots",
                "User acceptance study (SUS / UTAUT framework)",
                "Clinical validation with licensed psychologists"])


# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 26 — Thank You
# ══════════════════════════════════════════════════════════════════════════════
s = new_slide()
set_bg(s, GREEN_DARK)

circ2 = s.shapes.add_shape(9, Inches(-1.5), Inches(6), Inches(7), Inches(7))
circ2.fill.solid(); circ2.fill.fore_color.rgb = GREEN_MID
circ2.line.fill.background()

add_textbox(s, 1, 1.8, 12, 2.2,
            "Thank You", font_size=80, bold=True, color=WHITE, align=PP_ALIGN.CENTER)

add_textbox(s, 2, 4.2, 10, 0.7,
            "MindCare AI — Chatbot for Mental Health Support",
            font_size=22, color=GREEN_LIGHT, align=PP_ALIGN.CENTER, italic=True)

div3 = s.shapes.add_shape(1, Inches(2.5), Inches(5.1), Inches(9.2), Inches(0.04))
div3.fill.solid(); div3.fill.fore_color.rgb = GREEN_MID; div3.line.fill.background()

add_textbox(s, 1.5, 5.4, 11, 1.8,
            "Under Supervision of:\nAsst. Prof. Shivangee Nagar  |  Dept. of CSE, JLU-FAST",
            font_size=15, color=GREEN_LIGHT, align=PP_ALIGN.CENTER)

add_textbox(s, 1.5, 7.0, 11, 1,
            "Anuj Yadav (Jlu08469)   •   Aryan Soni (Jlu07925)",
            font_size=16, color=WHITE, align=PP_ALIGN.CENTER, bold=True)

tech_tags = ["FastAPI", "Google Gemini", "TF-IDF + SVM", "SQLite", "SSE Streaming", "178 Tests"]
for i, t in enumerate(tech_tags):
    add_textbox(s, 0.6 + i * 2.2, 8.4, 2.0, 0.42, t,
                font_size=11, color=WHITE, bg_color=GREEN_MID,
                align=PP_ALIGN.CENTER, bold=True)

add_textbox(s, 0, 9.9, 14.22, 0.4,
            "Phase 1 ✓  •  Phase 2 ✓  •  Phase 3 ✓  —  178/178 Tests Passing",
            font_size=12, color=AMBER, align=PP_ALIGN.CENTER, bold=True)


# ══════════════════════════════════════════════════════════════════════════════
# Save
# ══════════════════════════════════════════════════════════════════════════════
out_path = "Mental health support ppt (1).pptx"
prs.save(out_path)
print(f"Saved: {out_path}")
print(f"Total slides: {len(prs.slides)}")
