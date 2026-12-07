"""
MindCare AI — Screening Service
PHQ-9 and GAD-7: official content, authoritative scoring, and the item-9 safety workflow.

Sources (wording, response options, scoring and cut-points):
  • PHQ-9 — Kroenke K, Spitzer RL, Williams JBW. "The PHQ-9: validity of a brief depression
    severity measure." J Gen Intern Med. 2001;16(9):606-613. Developed by Drs. Spitzer,
    Williams, Kroenke and colleagues with an educational grant from Pfizer Inc.
    Item wording / response options as reproduced by the American Psychological Association
    (apa.org / apaservices.org PHQ-9 instrument page).
  • GAD-7 — Spitzer RL, Kroenke K, Williams JBW, Löwe B. "A brief measure for assessing
    generalized anxiety disorder: the GAD-7." Arch Intern Med. 2006;166(10):1092-1097.
    Item wording / cut-points as reproduced by the American Psychological Association.

IMPORTANT — the `text` of every question below is the validated instrument wording and must
not be edited. The `explanation` strings are separate, simplified helper text shown *alongside*
the official wording; they are not part of the instrument and never affect scoring.
The optional functional-impact item is stored separately and is NOT included in the total score.
"""
from typing import Optional

from fastapi import HTTPException, status
from sqlalchemy.orm import Session

from backend.database import repository as repo
from backend.database.models import Screening, ScreeningType
from backend.schemas.screening import (
    ImpactQuestionOut,
    SafetyFollowupOut,
    SafetyFollowupQuestionOut,
    ScreeningInfoOut,
    ScreeningQuestionOut,
    ScreeningResultOut,
    ScreeningSafetyOut,
)
from backend.services.safety_service import CRISIS_RESOURCE_LINES, determine_safety_route


# ─── Standard response scale (identical for PHQ-9 and GAD-7) ──────────────────
_OPTIONS = [
    {"value": 0, "label": "Not at all"},
    {"value": 1, "label": "Several days"},
    {"value": 2, "label": "More than half the days"},
    {"value": 3, "label": "Nearly every day"},
]

# ─── Functional-impact item (same wording on both instruments) — NOT scored ───
_IMPACT_QUESTION = (
    "If you checked off any problems, how difficult have these problems made it for you to "
    "do your work, take care of things at home, or get along with other people?"
)
_IMPACT_OPTIONS = [
    {"value": 0, "label": "Not difficult at all"},
    {"value": 1, "label": "Somewhat difficult"},
    {"value": 2, "label": "Very difficult"},
    {"value": 3, "label": "Extremely difficult"},
]
_IMPACT_NOTE = (
    "This extra question is not part of your score. It simply helps describe how much "
    "these problems affect your daily life."
)

_DISCLAIMER = (
    "Screening scores are not a medical diagnosis. They are a starting point for a "
    "conversation with a qualified health professional."
)

_INSTRUMENTS: dict[str, dict] = {
    "PHQ9": {
        "label": "PHQ-9",
        "title": "PHQ-9 (Patient Health Questionnaire-9)",
        "topic": "depression symptoms",
        "max_score": 27,
        "safety_index": 8,  # item 9 — thoughts of being better off dead / self-harm
        "prompt": "Over the last two weeks, how often have you been bothered by any of the following problems?",
        "source": (
            "Official PHQ-9 (Spitzer, Williams, Kroenke et al.; Pfizer educational grant), "
            "wording and scoring as published by the American Psychological Association."
        ),
        # (official wording, simplified explanation)
        "questions": [
            ("Little interest or pleasure in doing things",
             "Not enjoying things you usually like, or not feeling interested in your normal activities."),
            ("Feeling down, depressed, or hopeless",
             "Feeling sad, low, empty, or as if things will not get better."),
            ("Trouble falling or staying asleep, or sleeping too much",
             "Difficulty falling asleep, waking up often, or sleeping a lot more than usual."),
            ("Feeling tired or having little energy",
             "Feeling worn out or low on energy, even for simple everyday tasks."),
            ("Poor appetite or overeating",
             "Eating much less than usual, or much more than usual."),
            ("Feeling bad about yourself — or that you are a failure or have let yourself or your family down",
             "Being hard on yourself, feeling like a failure, or feeling you have let people down."),
            ("Trouble concentrating on things, such as reading the newspaper or watching television",
             "Finding it hard to focus on things like reading or watching TV."),
            ("Moving or speaking so slowly that other people could have noticed. Or the opposite — being so "
             "fidgety or restless that you have been moving around a lot more than usual",
             "Moving or talking so slowly that others noticed, or feeling so restless that you could not stay still."),
            ("Thoughts that you would be better off dead, or of hurting yourself in some way",
             "Thinking that you would be better off dead, or thinking about hurting yourself. "
             "If this is happening, support is available — you do not have to face it alone."),
        ],
        "bands": [
            (0, 4, "Minimal"),
            (5, 9, "Mild"),
            (10, 14, "Moderate"),
            (15, 19, "Moderately severe"),
            (20, 27, "Severe"),
        ],
    },
    "GAD7": {
        "label": "GAD-7",
        "title": "GAD-7 (Generalized Anxiety Disorder-7)",
        "topic": "anxiety symptoms",
        "max_score": 21,
        "safety_index": -1,
        "prompt": "Over the last two weeks, how often have you been bothered by the following problems?",
        "source": (
            "Official GAD-7 (Spitzer, Kroenke, Williams & Löwe, 2006), wording and scoring "
            "as published by the American Psychological Association."
        ),
        "questions": [
            ("Feeling nervous, anxious, or on edge",
             "Feeling worried, tense, or unable to settle."),
            ("Not being able to stop or control worrying",
             "Finding it hard to stop worrying once it starts."),
            ("Worrying too much about different things",
             "Worrying a lot about many different things."),
            ("Trouble relaxing",
             "Finding it hard to unwind or relax."),
            ("Being so restless that it is hard to sit still",
             "Feeling so restless that sitting still is difficult."),
            ("Becoming easily annoyed or irritable",
             "Getting annoyed or irritated more easily than usual."),
            ("Feeling afraid, as if something awful might happen",
             "Feeling afraid that something terrible could happen."),
        ],
        "bands": [
            (0, 4, "Minimal"),
            (5, 9, "Mild"),
            (10, 14, "Moderate"),
            (15, 21, "Severe"),
        ],
    },
}

# What each band means in everyday language. Deliberately neutral: a low score is not
# presented as proof of recovery and a high score is not presented as a diagnosis.
_BAND_MEANING = {
    "Minimal": "This suggests you have had few of these symptoms over the last two weeks.",
    "Mild": "This suggests you have had some of these symptoms over the last two weeks.",
    "Moderate": ("This suggests these symptoms may be noticeably affecting you. It could be worth "
                 "talking with a healthcare professional about how you have been feeling."),
    "Moderately severe": ("This suggests these symptoms may be having a significant effect on you. "
                          "Speaking with a healthcare professional soon could really help."),
    "Severe": ("This suggests these symptoms may be having a significant effect on you. "
               "Speaking with a healthcare professional soon could really help."),
}


# ─── Item-9 safety workflow ───────────────────────────────────────────────────
_FOLLOWUP_OPTIONS = [
    {"value": "yes", "label": "Yes"},
    {"value": "no", "label": "No"},
    {"value": "unsure", "label": "Not sure"},
]
_FOLLOWUP_QUESTIONS = [
    {"id": "thoughts_now", "text": "Are you having these thoughts right now?"},
    {"id": "safe_now", "text": "Do you feel able to keep yourself safe right now?"},
    {"id": "support_person", "text": "Is there someone you trust that you could reach out to today?"},
]

_SUPPORTIVE_SAFETY_MESSAGE = (
    "Thank you for answering. Having these thoughts from time to time is something many people "
    "experience, and it is still worth taking seriously. Please consider talking to a doctor, "
    "counsellor, or someone you trust about it soon. If the thoughts become stronger or you feel "
    "unsafe at any point, please contact one of the support lines below straight away."
)


def _get_instrument(instrument_key: str) -> dict:
    inst = _INSTRUMENTS.get(instrument_key.upper())
    if not inst:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Unknown instrument: {instrument_key}")
    return inst


def severity_for(instrument_key: str, score: int) -> str:
    """Map a total score to the standard severity label."""
    inst = _get_instrument(instrument_key)
    for lo, hi, label in inst["bands"]:
        if lo <= score <= hi:
            return label
    return inst["bands"][-1][2]


def get_bands(instrument_key: str) -> list[dict]:
    return [{"min": lo, "max": hi, "label": label} for lo, hi, label in _get_instrument(instrument_key)["bands"]]


def get_max_score(instrument_key: str) -> int:
    return _get_instrument(instrument_key)["max_score"]


def get_label(instrument_key: str) -> str:
    return _get_instrument(instrument_key)["label"]


def get_question_labels(instrument_key: str) -> list[str]:
    """Official item wording (used by the dashboard for per-question charts)."""
    return [q for q, _ in _get_instrument(instrument_key)["questions"]]


def impact_label(value: Optional[int]) -> Optional[str]:
    if value is None:
        return None
    for opt in _IMPACT_OPTIONS:
        if opt["value"] == value:
            return opt["label"]
    return None


def build_interpretation(instrument_key: str, score: int, severity: str) -> str:
    inst = _get_instrument(instrument_key)
    return (
        f"Your {inst['label']} score is {score} out of {inst['max_score']}, which falls in the "
        f"{severity.lower()} range. {_BAND_MEANING.get(severity, '')} {_DISCLAIMER}"
    )


# ─── Public interface ────────────────────────────────────────────────────────

def get_screening_info(instrument_key: str) -> ScreeningInfoOut:
    inst = _get_instrument(instrument_key)
    return ScreeningInfoOut(
        type=instrument_key.upper(),
        title=inst["title"],
        questions=[
            ScreeningQuestionOut(index=i, text=official, explanation=simple)
            for i, (official, simple) in enumerate(inst["questions"])
        ],
        options=_OPTIONS,
        prompt=inst["prompt"],
        period="Over the last two weeks",
        max_score=inst["max_score"],
        bands=get_bands(instrument_key),
        impact_question=ImpactQuestionOut(text=_IMPACT_QUESTION, options=_IMPACT_OPTIONS, note=_IMPACT_NOTE),
        safety_item_index=inst["safety_index"] if inst["safety_index"] >= 0 else None,
        source=inst["source"],
        disclaimer=_DISCLAIMER,
    )


def build_item9_safety(answer: int) -> ScreeningSafetyOut:
    """
    Safety block for PHQ-9 item 9 > 0.

    Does NOT assume imminent danger: the user is offered support lines straight away and a short
    check-in (follow-up questions) whose answers determine how strongly we escalate.
    """
    if answer >= 2:
        level = "ELEVATED"
        message = (
            "You answered that thoughts of being better off dead or of hurting yourself have been "
            "present on more than half the days. Thank you for being honest — that takes courage. "
            "You do not have to deal with this alone, and help is available right now."
        )
    else:
        level = "CHECK_IN"
        message = (
            "You answered that you have had thoughts of being better off dead or of hurting yourself "
            "on some days. Thank you for being honest. These thoughts deserve care, and support is "
            "available if you want it."
        )
    return ScreeningSafetyOut(
        level=level,
        message=message,
        resources=list(CRISIS_RESOURCE_LINES),
        follow_up_questions=[
            SafetyFollowupQuestionOut(id=q["id"], text=q["text"], options=_FOLLOWUP_OPTIONS)
            for q in _FOLLOWUP_QUESTIONS
        ],
    )


def _result_from_record(r: Screening, with_safety: bool) -> ScreeningResultOut:
    key = r.screening_type.value
    inst = _INSTRUMENTS[key]
    safety = None
    if with_safety and r.safety_flagged and inst["safety_index"] >= 0:
        safety = build_item9_safety(r.answers[inst["safety_index"]])
    followup_route = (r.safety_followup or {}).get("route") if r.safety_followup else None
    return ScreeningResultOut(
        id=r.id,
        screening_type=key,
        score=r.score,
        max_score=inst["max_score"],
        severity=r.severity,
        safety_flagged=r.safety_flagged,
        answers=r.answers,
        created_at=r.created_at,
        interpretation=build_interpretation(key, r.score, r.severity),
        functional_impact=r.functional_impact,
        functional_impact_label=impact_label(r.functional_impact),
        safety=safety,
        safety_followup_route=followup_route,
    )


def submit_screening(
    db: Session,
    user_id: int,
    instrument_key: str,
    answers: list[int],
    functional_impact: Optional[int] = None,
) -> ScreeningResultOut:
    """
    Authoritative scoring. The total is the plain sum of the standard items only —
    `functional_impact` is stored but never added to the score.
    """
    inst = _get_instrument(instrument_key)
    expected = len(inst["questions"])
    if len(answers) != expected:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"{instrument_key.upper()} requires exactly {expected} answers, got {len(answers)}.",
        )
    if any(a not in (0, 1, 2, 3) for a in answers):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Each answer must be 0, 1, 2, or 3.",
        )
    if functional_impact is not None and functional_impact not in (0, 1, 2, 3):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="functional_impact must be 0, 1, 2, or 3.",
        )

    score = sum(answers)                                   # standard items only
    severity = severity_for(instrument_key, score)

    safety_index = inst["safety_index"]
    safety_flagged = safety_index >= 0 and answers[safety_index] > 0

    record = repo.create_screening(
        db,
        user_id=user_id,
        screening_type=ScreeningType(instrument_key.upper()),
        score=score,
        severity=severity,
        answers=answers,
        safety_flagged=safety_flagged,
        functional_impact=functional_impact,
    )
    return _result_from_record(record, with_safety=True)


def assess_safety_followup(answers: dict[str, str]) -> str:
    """
    Turn the item-9 check-in answers into a safety route, reusing the existing safety layer's routes.

      safe_now == "no"                                  → CRITICAL   (immediate help)
      thoughts_now yes/unsure, or safe_now unsure       → HIGH_RISK  (strong real-world support)
      otherwise                                         → SUPPORTIVE (encourage professional support)

    Thoughts alone do not trigger CRITICAL — we do not assume imminent danger.
    """
    safe_now = answers.get("safe_now")
    thoughts_now = answers.get("thoughts_now")
    if safe_now == "no":
        return "CRITICAL"
    if thoughts_now in ("yes", "unsure") or safe_now == "unsure":
        return "HIGH_RISK"
    return "SUPPORTIVE"


def submit_safety_followup(
    db: Session, user_id: int, screening_id: int, answers: dict[str, str]
) -> SafetyFollowupOut:
    """Record the item-9 check-in for one of the user's own flagged screenings."""
    record = repo.get_screening_for_user(db, screening_id, user_id)
    if record is None:
        # Same response for "missing" and "someone else's" — never reveal other users' records.
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Screening not found.")
    if not record.safety_flagged:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="This screening did not require a safety check-in.",
        )

    known = {q["id"] for q in _FOLLOWUP_QUESTIONS}
    clean = {k: v for k, v in answers.items() if k in known}
    route = assess_safety_followup(clean)
    repo.save_safety_followup(db, record, {"answers": clean, "route": route})

    if route == "SUPPORTIVE":
        message = _SUPPORTIVE_SAFETY_MESSAGE
        shown = False
    else:
        # Reuse the controlled crisis text from the existing safety layer
        decision = determine_safety_route(risk_level="CRITICAL" if route == "CRITICAL" else "HIGH")
        message = decision.response_text
        shown = decision.crisis_resources_shown

    return SafetyFollowupOut(
        screening_id=record.id,
        route=route,
        message=message,
        resources=list(CRISIS_RESOURCE_LINES),
        crisis_resources_shown=shown,
    )


def get_screening_history(db: Session, user_id: int) -> list[ScreeningResultOut]:
    return [_result_from_record(r, with_safety=False) for r in repo.get_screenings_for_user(db, user_id)]
