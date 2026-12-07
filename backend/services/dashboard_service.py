"""
MindCare AI — Dashboard Service

Builds the screening analytics the dashboard charts consume. Every number is calculated
from the authenticated user's stored screenings — nothing is hard-coded or simulated.

Scores are always the plain sum of the standard items (PHQ-9: 0–27, GAD-7: 0–21); the optional
functional-impact item is reported alongside but never added to a score.
"""
from __future__ import annotations

from datetime import date
from typing import Optional

from sqlalchemy.orm import Session

from backend.database import repository as repo
from backend.database.models import Screening
from backend.schemas.dashboard import (
    QuestionStat,
    ScreeningAnalytics,
    ScreeningFilters,
    ScreeningRecordOut,
    TypeAnalytics,
)
from backend.services import screening_service as ss

_TYPES = ("PHQ9", "GAD7")
_NOT_A_DIAGNOSIS = (
    "Screening scores are not a medical diagnosis, and a change in score is not a measure of "
    "recovery. Scores can vary from one occasion to the next."
)


def _plural(n: int) -> str:
    return "point" if n == 1 else "points"


def _change_text(label: str, previous: Optional[int], score: int) -> str:
    if previous is None:
        return f"This is your first {label} screening, so there is nothing to compare with yet."
    diff = score - previous
    if diff == 0:
        return f"Your score is the same as your previous {label} score ({previous})."
    direction = "higher" if diff > 0 else "lower"
    return (
        f"Your score is {abs(diff)} {_plural(abs(diff))} {direction} than your previous {label} "
        f"score ({previous}). Scores can change from week to week, so treat this as one data point."
    )


def _to_record(r: Screening, previous_score: Optional[int]) -> ScreeningRecordOut:
    key = r.screening_type.value
    max_score = ss.get_max_score(key)
    label = ss.get_label(key)
    return ScreeningRecordOut(
        id=r.id,
        screening_type=key,
        label=label,
        score=r.score,
        max_score=max_score,
        percent=round(r.score / max_score * 100, 1),
        severity=r.severity,
        created_at=r.created_at.isoformat(),
        answers=list(r.answers or []),
        functional_impact=r.functional_impact,
        functional_impact_label=ss.impact_label(r.functional_impact),
        safety_flagged=r.safety_flagged,
        previous_score=previous_score,
        change=None if previous_score is None else r.score - previous_score,
        change_text=_change_text(label, previous_score, r.score),
    )


def _type_analytics(key: str, records: list[ScreeningRecordOut]) -> TypeAnalytics:
    label = ss.get_label(key)
    bands = ss.get_bands(key)
    n_items = len(ss.get_question_labels(key))
    item_labels = ss.get_question_labels(key)

    # Per-question distribution across the (filtered) records
    stats: list[QuestionStat] = []
    for i in range(n_items):
        counts = {"0": 0, "1": 0, "2": 0, "3": 0}
        total = 0
        for rec in records:
            if i < len(rec.answers):
                counts[str(rec.answers[i])] += 1
                total += rec.answers[i]
        avg = round(total / len(records), 2) if records else 0.0
        stats.append(QuestionStat(index=i, label=item_labels[i], average=avg, counts=counts))

    distribution = {b["label"]: 0 for b in bands}
    for rec in records:
        distribution[rec.severity] = distribution.get(rec.severity, 0) + 1

    latest = records[-1] if records else None
    overall_change = (records[-1].score - records[0].score) if len(records) >= 2 else None

    return TypeAnalytics(
        screening_type=key,
        label=label,
        max_score=ss.get_max_score(key),
        bands=bands,
        count=len(records),
        latest=latest,
        overall_change=overall_change,
        summary_text=ss.build_interpretation(key, latest.score, latest.severity) if latest else None,
        question_stats=stats,
        severity_distribution=distribution,
    )


def get_screening_analytics(
    db: Session,
    user_id: int,
    screening_type: Optional[str] = None,
    start: Optional[date] = None,
    end: Optional[date] = None,
) -> ScreeningAnalytics:
    """
    Screening analytics for one user, optionally filtered by type and date range
    (both bounds inclusive, compared on the stored UTC date).
    """
    wanted = {screening_type.upper()} if screening_type and screening_type.upper() in _TYPES else set(_TYPES)

    all_rows = sorted(repo.get_screenings_for_user(db, user_id), key=lambda r: (r.created_at, r.id))

    # "previous score" is always taken from the user's full history of that type
    last_by_type: dict[str, int] = {}
    enriched: list[tuple[Screening, Optional[int]]] = []
    for r in all_rows:
        key = r.screening_type.value
        enriched.append((r, last_by_type.get(key)))
        last_by_type[key] = r.score

    records: list[ScreeningRecordOut] = []
    for r, prev in enriched:
        if r.screening_type.value not in wanted:
            continue
        d = r.created_at.date()
        if start and d < start:
            continue
        if end and d > end:
            continue
        records.append(_to_record(r, prev))

    by_type = {k: [rec for rec in records if rec.screening_type == k] for k in _TYPES}

    return ScreeningAnalytics(
        filters=ScreeningFilters(
            screening_type=screening_type.upper() if screening_type and screening_type.upper() in _TYPES else "ALL",
            start=start.isoformat() if start else None,
            end=end.isoformat() if end else None,
        ),
        total=len(records),
        records=records,
        phq9=_type_analytics("PHQ9", by_type["PHQ9"]),
        gad7=_type_analytics("GAD7", by_type["GAD7"]),
        disclaimer=_NOT_A_DIAGNOSIS,
    )
