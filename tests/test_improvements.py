"""
Tests for MindCare AI UI Improvements, Screening Enhancement,
Interactive Dashboard Analytics, and Conversational Intelligence.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi import HTTPException

from backend.database import repository as repo
from backend.database.models import MessageRole, ScreeningType
from backend.schemas.screening import SubmitScreeningRequest
from backend.services import (
    auth_service,
    chat_service,
    dashboard_service,
    llm_service,
    profile_service,
    response_composer,
    safety_service,
    screening_service,
)


# ══════════════════════════════════════════════════════════════════════════════
# 1. CONVERSATION & NAME RECOGNITION TESTS
# ══════════════════════════════════════════════════════════════════════════════

class TestNameAndContextExtraction:
    def test_hello_i_am_anuj(self):
        assert profile_service.extract_name("Hello, I am Anuj.") == "Anuj"
        assert profile_service.extract_name("hello iam anuj") == "Anuj"
        assert profile_service.extract_name("hello my name is anuj") == "Anuj"

    def test_read_think_respond_sequence_never_gives_unnecessary_replies(self):
        turns = [
            "I can't switch my brain off at night.",
            "I feel anxious about something I can't name.",
            "hello my name is anuj",
            "i fell unconfortable at night i get scary dreams",
            "i cant explain",
            "ok",
            "I've had a rough week and I'm not sure why.",
            "hello iam anuj",
        ]
        history: list[dict] = []
        ctx = profile_service.UserContext()
        replies: list[str] = []

        for t in turns:
            reading = response_composer.read_user_message(t, history, "calm")
            if reading.introduced_name:
                ctx.name = reading.introduced_name
            plan = response_composer.think_response_plan(reading, history, ctx)
            safety = safety_service.determine_safety_route("LOW", reading.effective_emotion)
            reply = response_composer.compose_response(reading, plan, safety, ctx)
            replies.append(reply)
            history.append({"role": "user", "content": t})
            history.append({"role": "assistant", "content": reply})

        # 1. Night brain off -> addresses sleep/awake
        assert "awake" in replies[0].lower() or "sleep" in replies[0].lower()
        # 2. Unnamed anxiety -> addresses anxious/uneasy feeling
        assert "anxious" in replies[1].lower() or "uneasy" in replies[1].lower()
        # 3. "hello my name is anuj" -> greets Anuj by name, NOT "Glad things feel calmer"
        assert "Anuj" in replies[2]
        assert "calmer" not in replies[2].lower()
        # 4. "i fell unconfortable at night i get scary dreams" -> addresses dreams/nightmares
        assert "dream" in replies[3].lower() or "nightmare" in replies[3].lower()
        # 5. "i cant explain" -> connects to dreams/night and does NOT repeat reply[3]
        assert replies[4] != replies[3]
        assert "dream" in replies[4].lower() or "words" in replies[4].lower()
        # 6. "ok" -> gentle pacing response, NOT "That's worth pausing on"
        assert "pausing on" not in replies[5].lower()
        # 7. "I've had a rough week and I'm not sure why." -> addresses rough week, NEVER "Good to hear"
        assert "rough" in replies[6].lower()
        assert "good to hear" not in replies[6].lower()
        # 8. "hello iam anuj" -> recognises "iam anuj" and greets Anuj
        assert "Anuj" in replies[7]

    def test_tired_since_morning_and_screening_test_flow(self):
        turns = [
            "i am felling very tired today",
            "since morning",
            "i have to give the screening test",
        ]
        history: list[dict] = []
        ctx = profile_service.UserContext()
        replies: list[str] = []

        for t in turns:
            reading = response_composer.read_user_message(t, history, "low")
            plan = response_composer.think_response_plan(reading, history, ctx)
            safety = safety_service.determine_safety_route("LOW", reading.effective_emotion)
            reply = response_composer.compose_response(reading, plan, safety, ctx)
            replies.append(reply)
            history.append({"role": "user", "content": t})
            history.append({"role": "assistant", "content": reply})

        # Turn 1: "i am felling very tired today" -> talks about feeling tired/drained today
        assert "tired" in replies[0].lower() or "drained" in replies[0].lower()
        assert "feeling this low" not in replies[0].lower()

        # Turn 2: "since morning" -> directly references "since morning" and exhaustion/tiredness
        assert "since morning" in replies[1].lower()
        assert "holding it all in alone" not in replies[1].lower()

        # Turn 3: "i have to give the screening test" -> talks about PHQ-9 / GAD-7 screening tab, NOT university exams!
        assert "screening" in replies[2].lower()
        assert "exams approaching" not in replies[2].lower()

    def test_my_name_is_anuj(self):
        assert profile_service.extract_name("My name is Anuj.") == "Anuj"

    def test_im_anuj_variants(self):
        assert profile_service.extract_name("I'm Anuj.") == "Anuj"
        assert profile_service.extract_name("You can call me Anuj.") == "Anuj"
        assert profile_service.extract_name("People call me Anuj.") == "Anuj"

    def test_name_and_university_student(self):
        msg = "My name is Anuj and I am a university student."
        assert profile_service.extract_name(msg) == "Anuj"
        assert profile_service.extract_facts(msg) == {"occupation": "university student"}

    def test_university_student_not_treated_as_name(self):
        msg = "I am a university student."
        assert profile_service.extract_name(msg) is None
        assert profile_service.extract_facts(msg) == {"occupation": "university student"}

    def test_stressed_about_exams_not_treated_as_name(self):
        assert profile_service.extract_name("I am stressed about exams.") is None

    def test_trouble_sleeping_not_treated_as_name(self):
        assert profile_service.extract_name("I am having trouble sleeping.") is None
        assert profile_service.extract_name("I'm struggling with concentration.") is None

    def test_possessive_and_negation_ignored(self):
        assert profile_service.extract_name("I am Anuj's friend.") is None
        assert profile_service.extract_name("I am not Anuj.") is None


class TestConversationalMemoryAndFollowup:
    def _make_user(self, db, email="anuj@example.com"):
        user, _ = auth_service.register_user(db, name="Account Holder", email=email, password="password123")
        return user

    def test_profile_remembers_name_across_conversations(self, db):
        user = self._make_user(db)
        s1 = chat_service.create_session(db, user_id=user.id, title="Session 1")

        # User introduces themselves in Session 1
        rem = profile_service.remember_from_message(db, user.id, "Hello, I am Anuj.")
        assert rem.name == "Anuj"
        assert rem.name_saved is True

        repo.create_message(db, session_id=s1.id, role=MessageRole.user, content="Hello, I am Anuj.")

        # Start a brand new conversation (Session 2) — name is still known
        s2 = chat_service.create_session(db, user_id=user.id, title="Session 2")
        history_s2 = chat_service.load_context(db, s2.id, max_messages=10)
        ctx = profile_service.resolve_user_context(db, user.id, history_s2, "I am stressed about exams.")
        assert ctx.name == "Anuj"

        # Returning to Session 1 preserves full message history
        history_s1 = chat_service.load_context(db, s1.id, max_messages=10)
        assert len(history_s1) == 1
        assert history_s1[0]["content"] == "Hello, I am Anuj."

    def test_followup_connects_concentration_to_exams(self, db):
        user = self._make_user(db, email="student@example.com")
        s = chat_service.create_session(db, user_id=user.id)

        repo.create_message(db, session_id=s.id, role=MessageRole.user, content="Hello, I am Anuj.")
        repo.create_message(db, session_id=s.id, role=MessageRole.assistant, content="Hello, Anuj! What has been on your mind today?")
        repo.create_message(db, session_id=s.id, role=MessageRole.user, content="I am a university student and I am preparing for my university examinations.")
        repo.create_message(db, session_id=s.id, role=MessageRole.assistant, content="How is your exam preparation going?")

        history = chat_service.load_context(db, s.id, max_messages=10)
        ctx = profile_service.resolve_user_context(db, user.id, history, "I am struggling with concentration.")
        assert ctx.name == "Anuj"
        assert ctx.occupation == "university student"

        safety = safety_service.determine_safety_route("LOW", "anxious")
        reply = chat_service._compose_offline_fallback("I am struggling with concentration.", history, safety, ctx)
        assert "concentrat" in reply.lower()
        assert "exam" in reply.lower()

    def test_followup_connects_sleep_to_exam_stress(self, db):
        user = self._make_user(db, email="sleep@example.com")
        s = chat_service.create_session(db, user_id=user.id)
        repo.create_message(db, session_id=s.id, role=MessageRole.user, content="I am stressed about exams.")
        history = chat_service.load_context(db, s.id, max_messages=10)
        ctx = profile_service.resolve_user_context(db, user.id, history, "I am having trouble sleeping.")
        safety = safety_service.determine_safety_route("MODERATE", "anxious")
        reply = chat_service._compose_offline_fallback("I am having trouble sleeping.", history, safety, ctx)
        assert "sleep" in reply.lower() or "rest" in reply.lower()

    def test_privacy_controls_disable_and_forget(self, db):
        user = self._make_user(db, email="privacy@example.com")
        profile_service.remember_from_message(db, user.id, "My name is Anuj and I am a university student.")
        view = profile_service.get_profile_view(db, user.id)
        assert view["preferred_name"] == "Anuj"
        assert view["facts"].get("occupation") == "university student"

        # Forget clears stored details while keeping memory_enabled True
        cleared = profile_service.forget(db, user.id)
        assert cleared["preferred_name"] is None
        assert cleared["facts"] == {}
        assert cleared["memory_enabled"] is True

        # Turning memory off prevents saving and erases stored profile data
        profile_service.set_memory_enabled(db, user.id, False)
        rem = profile_service.remember_from_message(db, user.id, "My name is Anuj.")
        assert rem.name == "Anuj"
        assert rem.name_saved is False
        assert profile_service.get_profile_view(db, user.id)["preferred_name"] is None

    def test_system_prompt_includes_known_user_context(self):
        prompt = llm_service._build_system_prompt(
            "NORMAL",
            user_name="Anuj",
            user_facts={"occupation": "university student"},
            earlier_summary="Preparing for university exams",
        )
        assert "Anuj" in prompt
        assert "university student" in prompt
        assert "Preparing for university exams" in prompt


# ══════════════════════════════════════════════════════════════════════════════
# 2. SCREENING TESTS (PHQ-9 & GAD-7 boundaries, validation, Q9 safety)
# ══════════════════════════════════════════════════════════════════════════════

class TestScreeningBoundariesAndSafety:
    def _make_user(self, db, email="screen@example.com"):
        user, _ = auth_service.register_user(db, name="Screen User", email=email, password="password123")
        return user

    @pytest.mark.parametrize(
        "score,expected",
        [
            (0, "Minimal"),
            (4, "Minimal"),
            (5, "Mild"),
            (9, "Mild"),
            (10, "Moderate"),
            (14, "Moderate"),
            (15, "Moderately severe"),
            (19, "Moderately severe"),
            (20, "Severe"),
            (27, "Severe"),
        ],
    )
    def test_phq9_every_severity_boundary(self, score, expected):
        assert screening_service.severity_for("PHQ9", score) == expected

    @pytest.mark.parametrize(
        "score,expected",
        [
            (0, "Minimal"),
            (4, "Minimal"),
            (5, "Mild"),
            (9, "Mild"),
            (10, "Moderate"),
            (14, "Moderate"),
            (15, "Severe"),
            (21, "Severe"),
        ],
    )
    def test_gad7_every_severity_boundary(self, score, expected):
        assert screening_service.severity_for("GAD7", score) == expected

    def test_phq9_min_and_max_submission_and_impact_not_scored(self, db):
        user = self._make_user(db)
        res_min = screening_service.submit_screening(db, user.id, "PHQ9", [0] * 9, functional_impact=3)
        assert res_min.score == 0
        assert res_min.max_score == 27
        assert res_min.severity == "Minimal"
        assert res_min.functional_impact == 3
        assert res_min.functional_impact_label == "Extremely difficult"
        assert res_min.safety_flagged is False

        res_max = screening_service.submit_screening(db, user.id, "PHQ9", [3] * 9, functional_impact=2)
        assert res_max.score == 27
        assert res_max.severity == "Severe"
        assert res_max.safety_flagged is True
        assert res_max.safety is not None
        assert res_max.safety.level == "ELEVATED"

    def test_gad7_min_and_max_submission_and_impact_not_scored(self, db):
        user = self._make_user(db, email="gad@example.com")
        res_min = screening_service.submit_screening(db, user.id, "GAD7", [0] * 7, functional_impact=2)
        assert res_min.score == 0
        assert res_min.max_score == 21
        assert res_min.severity == "Minimal"
        assert res_min.functional_impact == 2

        res_max = screening_service.submit_screening(db, user.id, "GAD7", [3] * 7)
        assert res_max.score == 21
        assert res_max.severity == "Severe"
        assert res_max.safety_flagged is False

    def test_invalid_screening_responses_rejected(self, db):
        user = self._make_user(db, email="invalid@example.com")
        # Wrong answer count
        with pytest.raises(HTTPException) as exc1:
            screening_service.submit_screening(db, user.id, "PHQ9", [0, 1, 2])
        assert exc1.value.status_code == 422

        # Out-of-range answer value
        with pytest.raises(Exception):
            SubmitScreeningRequest(answers=[0, 0, 0, 0, 0, 0, 0, 0, 4])

        # Out-of-range functional_impact
        with pytest.raises(Exception):
            SubmitScreeningRequest(answers=[0] * 9, functional_impact=5)

    def test_phq9_question_9_safety_workflow(self, db):
        user = self._make_user(db, email="q9@example.com")
        # Q9 = 1 -> CHECK_IN level (does not assume imminent danger)
        res = screening_service.submit_screening(db, user.id, "PHQ9", [0, 0, 0, 0, 0, 0, 0, 0, 1])
        assert res.safety_flagged is True
        assert res.safety is not None
        assert res.safety.level == "CHECK_IN"
        assert len(res.safety.follow_up_questions) == 3

        # Follow-up 1: safe right now & no active thoughts -> SUPPORTIVE
        out_sup = screening_service.submit_safety_followup(
            db, user.id, res.id, {"thoughts_now": "no", "safe_now": "yes", "support_person": "yes"}
        )
        assert out_sup.route == "SUPPORTIVE"

        # Follow-up 2: active thoughts -> HIGH_RISK
        out_high = screening_service.submit_safety_followup(
            db, user.id, res.id, {"thoughts_now": "yes", "safe_now": "yes", "support_person": "yes"}
        )
        assert out_high.route == "HIGH_RISK"
        assert out_high.crisis_resources_shown is True

        # Follow-up 3: not able to keep safe -> CRITICAL
        out_crit = screening_service.submit_safety_followup(
            db, user.id, res.id, {"thoughts_now": "yes", "safe_now": "no", "support_person": "no"}
        )
        assert out_crit.route == "CRITICAL"
        assert out_crit.crisis_resources_shown is True


# ══════════════════════════════════════════════════════════════════════════════
# 3. DASHBOARD ANALYTICS TESTS
# ══════════════════════════════════════════════════════════════════════════════

class TestDashboardAnalytics:
    def _make_user(self, db, email="dash@example.com"):
        user, _ = auth_service.register_user(db, name="Dash User", email=email, password="password123")
        return user

    def test_empty_dashboard_state(self, db):
        user = self._make_user(db)
        analytics = dashboard_service.get_screening_analytics(db, user.id)
        assert analytics.total == 0
        assert analytics.records == []
        assert analytics.phq9.count == 0
        assert analytics.phq9.latest is None
        assert analytics.gad7.count == 0
        assert analytics.gad7.latest is None

    def test_dashboard_tracks_scores_deltas_and_filters(self, db):
        user = self._make_user(db, email="dash2@example.com")
        # First PHQ-9: score 6 (Mild)
        screening_service.submit_screening(db, user.id, "PHQ9", [1, 1, 1, 1, 1, 1, 0, 0, 0], functional_impact=1)
        # Second PHQ-9: score 12 (Moderate), change = +6
        screening_service.submit_screening(db, user.id, "PHQ9", [2, 2, 2, 2, 2, 2, 0, 0, 0], functional_impact=2)
        # First GAD-7: score 5 (Mild)
        screening_service.submit_screening(db, user.id, "GAD7", [1, 1, 1, 1, 1, 0, 0], functional_impact=1)

        analytics = dashboard_service.get_screening_analytics(db, user.id)
        assert analytics.total == 3
        assert analytics.phq9.count == 2
        assert analytics.gad7.count == 1
        assert analytics.phq9.latest.score == 12
        assert analytics.phq9.latest.previous_score == 6
        assert analytics.phq9.latest.change == 6
        assert analytics.phq9.latest.severity == "Moderate"
        assert "12 out of 27" in analytics.phq9.summary_text
        assert "not a medical diagnosis" in analytics.phq9.summary_text.lower()

        # Per-question average for PHQ-9 Q1 across [1, 2] is 1.5
        assert analytics.phq9.question_stats[0].average == 1.5

        # Filter by GAD7 only
        gad_only = dashboard_service.get_screening_analytics(db, user.id, screening_type="GAD7")
        assert gad_only.total == 1
        assert gad_only.records[0].screening_type == "GAD7"

        # Future date filter excludes today's records
        tomorrow = datetime.now(timezone.utc).date() + timedelta(days=1)
        empty_future = dashboard_service.get_screening_analytics(db, user.id, start=tomorrow)
        assert empty_future.total == 0


# ══════════════════════════════════════════════════════════════════════════════
# 4. UI VERIFICATION TESTS
# ══════════════════════════════════════════════════════════════════════════════

class TestFrontendUICleanliness:
    def test_custom_cursor_and_emotion_badges_removed_and_charts_present(self):
        html_path = Path(__file__).parent.parent / "frontend" / "mindcare-frontend.html"
        html = html_path.read_text(encoding="utf-8")

        # 1. Custom cursor is completely gone
        assert "cursor:none" not in html
        assert "cursor-dot" not in html
        assert "cursor-ring" not in html
        assert "cursor:default" in html
        assert "cursor:pointer" in html

        # 2. Emotion/confidence chat bubble badges are gone
        assert "EMO_TONES" not in html

        # 3. Interactive screening dashboard charts and filters exist
        for chart_id in ("phqTrendChart", "gadTrendChart", "compareChart", "severityChart", "questionDistChart"):
            assert chart_id in html
        assert "dashTypeFilter" in html
        assert "dashStartDate" in html
        assert "dashEndDate" in html

        # 4. Interactive Calm & Focus Toolkit (Breathing Pacer, 5-4-3-2-1 Grounding, Study Timer) exists
        for tool_id in ("panel-calm", "breathOrb", "groundInputsList", "timerClockDisplay", "starterGreetingBtn"):
            assert tool_id in html

    def test_hinglish_detection_and_response(self):
        from backend.services import response_composer, safety_service, profile_service

        assert response_composer.is_hinglish("bhai aaj bahut thakan ho rahi hai") is True
        assert response_composer.is_hinglish("mera exam hai aur maine kuch nahi padha") is True
        assert response_composer.is_hinglish("I am feeling very tired today") is False

        reading = response_composer.read_user_message(
            "mera exam hai aur maine kuch nahi padha, mujhe tips do",
            history=[],
            detected_emotion="anxious",
        )
        assert reading.is_hinglish is True
        plan = response_composer.think_response_plan(reading, [], profile_service.UserContext(name="Aryan"))
        safety = safety_service.determine_safety_route("LOW", "anxious")
        reply = response_composer.compose_response(reading, plan, safety, profile_service.UserContext(name="Aryan"))
        assert "padhai" in reply.lower() or "syllabus" in reply.lower()
