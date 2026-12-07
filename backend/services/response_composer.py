"""
MindCare AI — Conversational NLU & Dynamic Response Composer

Provides fast, natural, context-aware conversational responses when no external
LLM API key is configured (or as a fallback if the external API is unreachable).

Key capabilities:
  • Normalizes common chat typos ("felling" → "feeling", "iam" → "I am",
    "unconfortable" → "uncomfortable", "cant" → "can't", etc.)
  • Distinguishes MindCare's own PHQ-9 / GAD-7 screening check-ins ("screening
    test", "take the screening") from academic exams
  • Separates everyday tiredness/fatigue ("feeling very tired today") from
    sadness/low mood
  • Tracks dialogue state across turns — when the assistant asks a question
    (e.g., "When did this start?", "Is it A or B?") and the user replies with a
    short follow-up ("since morning", "last night", "because of work", "both"),
    the composer directly answers that follow-up in context instead of resetting
    to a generic template
  • Dynamically reflects the user's own phrases and timeframe so replies read
    like a natural conversation rather than pre-written bucket responses
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

from backend.services import profile_service, safety_service


# ─── Chat typo & shorthand normalization ─────────────────────────────────────
_TYPO_REPLACEMENTS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\biam\b", re.IGNORECASE), "I am"),
    (re.compile(r"\bim\b", re.IGNORECASE), "I'm"),
    (re.compile(r"\bcant\b", re.IGNORECASE), "can't"),
    (re.compile(r"\bdont\b", re.IGNORECASE), "don't"),
    (re.compile(r"\bwont\b", re.IGNORECASE), "won't"),
    (re.compile(r"\bdidnt\b", re.IGNORECASE), "didn't"),
    (re.compile(r"\bdoesnt\b", re.IGNORECASE), "doesn't"),
    (re.compile(r"\bisnt\b", re.IGNORECASE), "isn't"),
    (re.compile(r"\bive\b", re.IGNORECASE), "I've"),
    (re.compile(r"\bidk\b", re.IGNORECASE), "I don't know"),
    (re.compile(r"\bfelling\b", re.IGNORECASE), "feeling"),
    (re.compile(r"\bsuggestioins\b", re.IGNORECASE), "suggestions"),
    (re.compile(r"\bsuggetions\b", re.IGNORECASE), "suggestions"),
    (re.compile(r"\bstree\b", re.IGNORECASE), "stress"),
    (re.compile(r"\bunconfortable\b", re.IGNORECASE), "uncomfortable"),
    (re.compile(
        r"\bfell\s+(uncomfortable|bad|sad|anxious|stressed|tired|low|scared|alone|exhausted|drained|weak)\b",
        re.IGNORECASE,
    ), r"feel \1"),
]


def normalize_chat_text(text: str) -> str:
    out = (text or "").strip()
    for pattern, repl in _TYPO_REPLACEMENTS:
        out = pattern.sub(repl, out)
    return out


# ─── Hinglish detection ───────────────────────────────────────────────────────
_HINGLISH_MARKERS = frozenset({
    "main", "mai", "mein", "mera", "meri", "mere", "mujhe", "mujhko", "hum", "hamara",
    "tum", "tumhara", "aap", "aapka", "kya", "kyu", "kyun", "kaise", "kab", "kaha", "kahan",
    "nahi", "nhi", "na", "haan", "han", "hai", "hain", "tha", "thi", "the", "ho", "hoon", "hu",
    "raha", "rahi", "rahe", "kar", "karna", "karke", "kiya", "karu", "karoon",
    "bahut", "bohot", "bht", "thoda", "zyada", "jyada", "kuch", "koi", "sab",
    "aaj", "kal", "abhi", "subah", "raat", "din", "shaam",
    "lag", "lagta", "lagti", "laga", "samajh", "pata", "maloom", "soch",
    "padhai", "padhna", "padha", "neend", "thakan", "thak", "pareshan", "tension",
    "darr", "dar", "akela", "mann", "man", "dil", "dimag", "dimaag", "zindagi",
    "bhai", "yaar", "dost", "ghar", "kaam", "baat", "batao", "bata", "madad",
    "acha", "accha", "theek", "thik", "bilkul", "shukriya", "dhanyawad",
    "aur", "lekin", "par", "toh", "bhi", "se", "ko", "ka", "ki", "ke", "pe", "वाले",
})

# Strong unambiguously-Hinglish words (even a single match in a short message triggers Hinglish)
_STRONG_HINGLISH_WORDS = frozenset({
    "mujhe", "mera", "meri", "mere", "tumhara", "aapka", "kya", "kyu", "kyun", "kaise",
    "nahi", "nhi", "bahut", "bohot", "padhai", "padha", "padhna", "neend", "thakan",
    "pareshan", "batao", "yaar", "bhai", "accha", "theek", "thik", "hoon", "raha", "rahi",
    "subah", "raat", "dimag", "dimaag", "zindagi", "lagta", "samajh", "karu", "karoon",
})


def is_hinglish(text: str) -> bool:
    """Return True if *text* is written in Hinglish (Hindi in Roman script)."""
    if not text:
        return False
    tokens = re.findall(r"[A-Za-z]+", text.lower())
    if not tokens:
        return False
    strong_hits = sum(1 for t in tokens if t in _STRONG_HINGLISH_WORDS)
    if strong_hits >= 1:
        return True
    total_hits = sum(1 for t in tokens if t in _HINGLISH_MARKERS)
    return total_hits >= 2

_TOPIC_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("screening_checkin", re.compile(
        r"\b(screening(?:\s+test)?|phq[\s\-]?9|gad[\s\-]?7|mental\s+health\s+(?:test|check|quiz)|take\s+a\s+screening)\b",
        re.IGNORECASE,
    )),
    ("nightmares", re.compile(
        r"\b(scary\s+dreams?|bad\s+dreams?|nightmares?|terrors?\s+at\s+night|dreaming|bure\s+sapne|darawne\s+sapne)\b",
        re.IGNORECASE,
    )),
    ("sleep", re.compile(
        r"\b(sleep(?:ing)?|insomnia|awake|at\s+night|switch\s+my\s+(?:brain|mind)\s+off|restless\s+at\s+night|waking\s+up|oversleep(?:ing)?|neend|so\s+nahi\s+pa)\b",
        re.IGNORECASE,
    )),
    ("tired_fatigue", re.compile(
        r"\b(tired|exhausted|drained|no\s+energy|low\s+energy|fatigued|sleepy|worn\s+out|burn(?:ed|t)?\s+out|thakan|thak\s+gaya|thak\s+gayi)\b",
        re.IGNORECASE,
    )),
    ("concentration", re.compile(
        r"\b(concentrat(?:e|ing|ion)|focus(?:ing)?|distract(?:ed|ion)|procrastinat(?:e|ing)|attention|dhyan\s+nahi|focus\s+nahi)\b",
        re.IGNORECASE,
    )),
    ("exams_study", re.compile(
        r"\b(exams?|examinations?|midterms?|finals?|university|college|school|study(?:ing|ied)?|grades?|assignments?|classes|semester|student|syllabus|padhai|padhna|padha|(?!screening\s+)test\s+(?:tomorrow|next\s+week|coming\s+up|prep|stress))\b",
        re.IGNORECASE,
    )),
    ("friends_social", re.compile(
        r"\b(friends?|ignored\s+me|ignoring\s+me|left\s+out|lonely|loneliness|alone|relationship|partner|breakup|argument|nobody\s+talks)\b",
        re.IGNORECASE,
    )),
    ("family_home", re.compile(
        r"\b(family|parents?|mother|father|mom|dad|siblings?|brother|sister|home)\b",
        re.IGNORECASE,
    )),
    ("work_burnout", re.compile(
        r"\b(work(?:load)?|job|boss|manager|career|deadlines?|office|colleagues?|interview)\b",
        re.IGNORECASE,
    )),
    ("rough_period", re.compile(
        r"\b(rough\s+week|terrible\s+day|bad\s+day|hard\s+week|tough\s+(?:day|week)|everything\s+is\s+going\s+wrong|awful\s+day)\b",
        re.IGNORECASE,
    )),
    ("unnamed_anxiety", re.compile(
        r"\b(anxious|anxiety|worried|worry|nervous|on\s+edge|panic(?:ky|king)?|uncomfortable|uneasy|scared|afraid|overwhelmed|stressed|stress|restless)\b",
        re.IGNORECASE,
    )),
    ("low_mood", re.compile(
        r"\b(sad|down|depressed|empty|hopeless|worthless|crying|low|failure|grief|numb)\b",
        re.IGNORECASE,
    )),
]

# Short follow-up / timeframe answers ("since morning", "for 3 days", "since yesterday", "just today")
_TIMEFRAME_FOLLOWUP_RE = re.compile(
    r"^\s*(?:it\s+started\s+|been\s+like\s+this\s+|i\s+have\s+felt\s+like\s+this\s+)?(?:since|from|for|all|just|only|around|about)\s+"
    r"(morning|this\s+morning|today|last\s+night|yesterday|tonight|a\s+few\s+(?:days|hours|weeks)|(?:\d+|two|three|four|five|several)\s+(?:days|hours|weeks|months)|a\s+(?:week|month|while|long\s+time)|waking\s+up|the\s+morning|afternoon|evening)\b.*$",
    re.IGNORECASE,
)

_HARD_TO_EXPLAIN_RE = re.compile(
    r"\b(can'?t\s+explain|cannot\s+explain|hard\s+to\s+explain|don'?t\s+know\s+(?:how\s+to\s+explain|why|what)|not\s+sure\s+why|no\s+idea\s+why|hard\s+to\s+put\s+into\s+words)\b",
    re.IGNORECASE,
)
_ABOUT_BOT_RE = re.compile(
    r"\b(purpose\s+of\s+talking|why\s+(?:should|would|do)\s+i\s+talk\s+(?:to|with)\s+you|what\s+is\s+your\s+purpose|who\s+are\s+you|what\s+are\s+you|what\s+(?:can|do)\s+you\s+do|how\s+can\s+you\s+help\s+me)\b",
    re.IGNORECASE,
)
_ASKING_HELP_RE = re.compile(
    r"\b(what\s+should\s+i\s+do|what\s+can\s+i\s+do|can\s+you\s+(?:help|give|suggest|share)|help\s+me|how\s+(?:do|can|to)\s+(?:i\s+)?(?:stop|deal|cope|fix|handle|study|focus|relax|calm|feel\s+better)|(?:give\s+me\s+|any\s+|some\s+)?(?:tips?|advice|suggestions?|strategies|ideas|ways\s+to))\b",
    re.IGNORECASE,
)
_POSITIVE_RE = re.compile(
    r"\b(doing\s+(?:okay|ok|good|well|fine|better)|feeling\s+(?:okay|ok|good|better|calm|great)|had\s+a\s+good\s+day|much\s+better\s+today)\b",
    re.IGNORECASE,
)
_GREETING_ONLY_RE = re.compile(
    r"^\s*(hi+|hey+|hello+|hiya|namaste|good\s+(?:morning|afternoon|evening)|how\s+are\s+you(?:\s+doing)?)\s*[?.!]*\s*$",
    re.IGNORECASE,
)
_BRIEF_ACK_RE = re.compile(
    r"^\s*(ok|okay|k|kk|yes|yeah|yep|yup|no|nope|not\s+really|nothing\s+really|hmm+|uh\s*huh|sure|alright|right|thanks|thank\s+you|ty|i\s+see)\s*[.!]*\s*$",
    re.IGNORECASE,
)


def extract_topics(text: str) -> list[str]:
    clean = normalize_chat_text(text)
    found: list[str] = []
    for name, pat in _TOPIC_PATTERNS:
        if pat.search(clean):
            found.append(name)
    # Also catch plain "exam" or "test" when not preceded by "screening"
    if "screening_checkin" not in found and "exams_study" not in found:
        if re.search(r"\b(?<!screening\s)tests?\b", clean, re.IGNORECASE):
            found.append("exams_study")
    return found


@dataclass
class MessageReading:
    raw_text: str
    cleaned_text: str
    intent: str
    introduced_name: Optional[str] = None
    introduced_facts: dict[str, str] = field(default_factory=dict)
    current_topics: list[str] = field(default_factory=list)
    prior_topics: list[str] = field(default_factory=list)
    timeframe_phrase: Optional[str] = None
    effective_emotion: str = "neutral"
    is_hinglish: bool = False


def read_user_message(
    user_message: str,
    history: list[dict],
    detected_emotion: str,
) -> MessageReading:
    cleaned = normalize_chat_text(user_message)
    intro_name = profile_service.extract_name(cleaned) or profile_service.extract_name(user_message)
    intro_facts = profile_service.extract_facts(cleaned) or profile_service.extract_facts(user_message)

    current_topics = extract_topics(cleaned)
    if intro_name and intro_facts.get("occupation") and current_topics == ["exams_study"]:
        if not re.search(r"\b(exam|test|stress|struggl|prepar|worr|hard|difficult)\b", cleaned, re.IGNORECASE):
            current_topics = []

    prior_topics: list[str] = []
    for msg in reversed(history):
        if msg.get("role") == "user":
            for t in extract_topics(msg.get("content", "")):
                if t not in prior_topics:
                    prior_topics.append(t)

    # Check if this is a timeframe answer to a prior question ("since morning", "for two days", etc.)
    tf_match = _TIMEFRAME_FOLLOWUP_RE.match(cleaned)
    timeframe_phrase: Optional[str] = None
    if tf_match and len(cleaned.split()) <= 7 and not current_topics:
        timeframe_phrase = cleaned.rstrip(".!")

    if _BRIEF_ACK_RE.match(cleaned):
        intent = "brief_ack"
    elif _GREETING_ONLY_RE.match(cleaned):
        intent = "greeting"
    elif _ABOUT_BOT_RE.search(cleaned):
        intent = "about_bot"
    elif intro_name and not current_topics:
        intent = "self_intro"
    elif timeframe_phrase:
        intent = "timeframe_followup"
    elif _HARD_TO_EXPLAIN_RE.search(cleaned) and len(cleaned.split()) <= 8:
        intent = "hard_to_explain"
    elif _ASKING_HELP_RE.search(cleaned):
        intent = "asking_help"
    elif _POSITIVE_RE.search(cleaned) and not any(t in current_topics for t in ("nightmares", "rough_period", "low_mood", "tired_fatigue")):
        intent = "positive_update"
    elif len(cleaned.split()) <= 7 and not current_topics and prior_topics and not cleaned.endswith("?"):
        intent = "short_followup"
    else:
        intent = "sharing"

    effective_emotion = detected_emotion
    if intent in ("greeting", "self_intro", "brief_ack", "about_bot"):
        effective_emotion = "neutral"
    elif intent == "positive_update":
        effective_emotion = "calm"
    elif "screening_checkin" in current_topics and len(current_topics) == 1:
        effective_emotion = "neutral"
    elif current_topics and effective_emotion in ("calm", "neutral"):
        if "nightmares" in current_topics or "unnamed_anxiety" in current_topics:
            effective_emotion = "anxious"
        elif "rough_period" in current_topics or "low_mood" in current_topics or "friends_social" in current_topics or "tired_fatigue" in current_topics:
            effective_emotion = "low"
        elif "exams_study" in current_topics or "concentration" in current_topics or "work_burnout" in current_topics:
            effective_emotion = "frustrated"
        elif "sleep" in current_topics:
            effective_emotion = "anxious"

    return MessageReading(
        raw_text=user_message,
        cleaned_text=cleaned,
        intent=intent,
        introduced_name=intro_name,
        introduced_facts=intro_facts,
        current_topics=current_topics,
        prior_topics=prior_topics,
        timeframe_phrase=timeframe_phrase,
        effective_emotion=effective_emotion,
        is_hinglish=is_hinglish(user_message) or is_hinglish(cleaned),
    )


@dataclass
class ResponsePlan:
    active_topic: Optional[str]
    secondary_topic: Optional[str]
    linked_prior_topic: Optional[str]
    use_name: Optional[str]
    summary_note: str
    last_user_message: str = ""
    last_bot_message: str = ""
    previous_bot_replies: set[str] = field(default_factory=set)


def think_response_plan(
    reading: MessageReading,
    history: list[dict],
    user_ctx: profile_service.UserContext,
) -> ResponsePlan:
    can_inherit_prior = reading.intent in (
        "timeframe_followup",
        "short_followup",
        "hard_to_explain",
        "brief_ack",
        "asking_help",
    )
    active_topic = reading.current_topics[0] if reading.current_topics else (
        reading.prior_topics[0] if (reading.prior_topics and can_inherit_prior) else None
    )
    secondary_topic = reading.current_topics[1] if len(reading.current_topics) > 1 else None

    linked_prior = None
    if reading.prior_topics:
        for pt in reading.prior_topics:
            if pt != active_topic:
                linked_prior = pt
                break
        if linked_prior is None and not reading.current_topics:
            linked_prior = reading.prior_topics[0]

    prev_bot = {
        m.get("content", "").strip()
        for m in history
        if m.get("role") == "assistant" and m.get("content")
    }
    last_bot_text = next(
        (m.get("content", "") for m in reversed(history) if m.get("role") == "assistant"),
        "",
    )
    last_user_text = next(
        (m.get("content", "") for m in reversed(history) if m.get("role") == "user"),
        "",
    )

    use_name: Optional[str] = None
    candidate_name = reading.introduced_name or user_ctx.name
    if candidate_name:
        if reading.introduced_name or not history:
            use_name = candidate_name
        elif candidate_name.lower() not in last_bot_text.lower() and reading.intent in ("hard_to_explain", "asking_help"):
            use_name = candidate_name

    note_parts = [f"intent={reading.intent}", f"emotion={reading.effective_emotion}"]
    if active_topic:
        note_parts.append(f"topic={active_topic}")
    if linked_prior:
        note_parts.append(f"prior_topic={linked_prior}")
    if candidate_name:
        note_parts.append(f"user_name={candidate_name}")

    return ResponsePlan(
        active_topic=active_topic,
        secondary_topic=secondary_topic,
        linked_prior_topic=linked_prior,
        use_name=use_name,
        summary_note=", ".join(note_parts),
        last_user_message=last_user_text,
        last_bot_message=last_bot_text,
        previous_bot_replies=prev_bot,
    )


def _pick_non_repeating(candidates: list[str], previous_replies: set[str]) -> str:
    for c in candidates:
        if c.strip() not in previous_replies:
            return c
    return candidates[0]


def compose_response(
    reading: MessageReading,
    plan: ResponsePlan,
    safety: safety_service.SafetyDecision,
    user_ctx: profile_service.UserContext,
) -> str:
    if safety.route in ("CRITICAL", "HIGH_RISK"):
        return safety.response_text

    name = plan.use_name
    occ = reading.introduced_facts.get("occupation") or user_ctx.occupation

    # 0. Hinglish offline fallback responses
    if reading.is_hinglish:
        topic = plan.active_topic or plan.linked_prior_topic
        addr = f"{name}, " if name else ""
        if reading.intent == "self_intro" and reading.introduced_name:
            return f"Namaste {reading.introduced_name}! Aapse milkar accha laga. Aaj aapke mann mein kya chal raha hai?"
        if reading.intent == "greeting":
            return f"Hello {name + '!' if name else '!'} Main yahan hoon aapki baat sunne ke liye. Aaj aap kaisa feel kar rahe hain?"
        if reading.intent == "about_bot":
            return (
                "Main MindCare hoon — ek safe aur private space jahan aap bina kisi judgment ke apni tension, exam stress, neend ki problem ya kisi bhi baat ko share kar sakte hain. "
                "Hum milkar practical steps bhi plan kar sakte hain. Aaj aap kis baare mein baat karna chahenge?"
            )
        if reading.intent == "asking_help" or topic in ("exams_study", "concentration"):
            return _pick_non_repeating([
                f"{addr}samajh sakta hoon, exam aur padhai ka pressure kaafi heavy lag sakta hai. Stress-free padhai ke liye yeh chhote steps try karein:\n"
                "• **15-minute starter rule** — poore syllabus ke bajaye sirf ek chhota topic uthayein aur 15 minute padhein.\n"
                "• **25/5 Pomodoro** — 25 minute focus ke saath padhai aur phir 5 minute ka screen-free break lein (Calm Tools tab mein Focus Timer bhi use kar sakte hain).\n"
                "• **Important topics pehle** — sabse high-weightage wale 2–3 topics ki chhoti list bana lein.\n\n"
                "Abhi sabse pehle kaunsa subject ya topic shuru karna aasaan lagega?",
                f"{addr}jab padhai shuru nahi hui hoti toh guilt aur tension dono badh jaate hain. Isko aasaan banane ke liye aaj sirf ek chapter ka target rakhein. Aapka exam kab hai aur kaunsa subject sabse mushkil lag raha hai?",
            ], plan.previous_bot_replies)
        if topic in ("tired_fatigue", "sleep", "nightmares"):
            return _pick_non_repeating([
                f"{addr}itni thakan ya neend poori na hone se poora din bhaari lagne lagta hai. Kya kal raat theek se neend nahi aayi, ya aaj kaam aur padhai ka load zyada tha?",
                f"{addr}jab body aur dimag dono thak jaate hain toh thoda rest lena bahut zaroori hota hai. Aap Calm Tools mein 1-minute Breathing Exercise bhi try kar sakte hain. Yeh thakan kab se feel ho rahi hai?",
            ], plan.previous_bot_replies)
        return _pick_non_repeating([
            f"{addr}main aapki baat samajh raha hoon. Jab mann mein bahut kuch chal raha ho toh usse share karne se halka lagta hai. Aaj sabse zyada kya cheez aapko pareshan kar rahi hai?",
            f"{addr}share karne ke liye shukriya — main yahan hoon. Kya aap thoda aur batana chahenge ki yeh kab se chal raha hai aur aapko kaisa feel ho raha hai?",
        ], plan.previous_bot_replies)

    # 1. Self-introduction
    if reading.intent == "self_intro":
        if occ:
            return (
                f"Nice to meet you, {reading.introduced_name}. "
                f"How has life as a {occ} been treating you lately?"
            )
        return f"Hello, {reading.introduced_name}! It's really nice to meet you. What has been on your mind today?"

    intro_prefix = f"Nice to meet you, {reading.introduced_name}. " if reading.introduced_name else ""

    # 2. Pure greeting
    if reading.intent == "greeting":
        low = reading.cleaned_text.lower()
        if "how are you" in low:
            if name:
                return f"I'm doing well, thank you for asking, {name}. How are you feeling today?"
            return "I'm doing well, thank you for asking. More importantly, how have you been feeling today?"
        if name:
            return _pick_non_repeating([
                f"Hello, {name}! How are you feeling today?",
                f"Hi {name} — good to see you here. What's on your mind today?",
            ], plan.previous_bot_replies)
        return _pick_non_repeating([
            "Hello! I'm glad you reached out. How are you feeling today?",
            "Hi there — I'm here and listening. What has been on your mind today?",
        ], plan.previous_bot_replies)

    # 2b. Meta-questions about MindCare's purpose or capabilities
    if reading.intent == "about_bot":
        return _pick_non_repeating([
            f"{intro_prefix}I'm MindCare — a private, judgment-free space where you can talk through whatever is on your mind, whether that's exam pressure, tiredness, trouble sleeping, or everyday stress. We can also break overwhelming tasks into practical, manageable steps together, and you can take PHQ-9 or GAD-7 check-ins whenever you'd like to track how you're doing. What would feel most helpful for you right now?",
            f"{intro_prefix}Think of talking with me as a safe space to unload stress, sort through your thoughts at your own pace, and brainstorm practical ways to cope with things like studying, sleep, or anxiety — without any judgment. Would you like to talk more about what's stressing you out today, or look at some practical tips together?",
        ], plan.previous_bot_replies)

    # 3. Timeframe follow-up ("since morning", "since last night", "for two days")
    if reading.intent == "timeframe_followup":
        tf = reading.timeframe_phrase or reading.cleaned_text
        prior = plan.active_topic or plan.linked_prior_topic
        if prior == "tired_fatigue":
            return _pick_non_repeating([
                f"Feeling that tired {tf.lower()} makes the whole day feel much longer. Did you wake up already feeling drained, or did your energy drop after your day started?",
                f"Carrying that exhaustion {tf.lower()} really wears you down. Have you been able to take even a short break to rest today, or have you had to keep pushing through?",
            ], plan.previous_bot_replies)
        if prior in ("nightmares", "sleep"):
            return _pick_non_repeating([
                f"Dealing with broken sleep {tf.lower()} leaves your whole body running on empty. Are you mostly struggling to fall asleep, or waking up unsettled during the night?",
                f"Having your rest disrupted {tf.lower()} is exhausting. Has anything stressful been on your mind before bedtime?",
            ], plan.previous_bot_replies)
        if prior in ("unnamed_anxiety", "exams_study", "work_burnout"):
            return _pick_non_repeating([
                f"Holding onto that tension {tf.lower()} is really draining. Did something specific happen around then to trigger it, or did it build up gradually?",
                f"Feeling that way {tf.lower()} takes a lot out of you. What part of today has felt the most overwhelming?",
            ], plan.previous_bot_replies)
        return _pick_non_repeating([
            f"Feeling like that {tf.lower()} can really wear you down. Did something specific happen around then, or did the feeling come on by itself?",
            f"Carrying that {tf.lower()} is exhausting. Has anything today helped even a little bit, or has it felt steady the whole time?",
        ], plan.previous_bot_replies)

    # 4. Short conversational follow-up answering the bot's previous question
    if reading.intent == "short_followup":
        prior = plan.active_topic or plan.linked_prior_topic
        if prior == "tired_fatigue":
            return _pick_non_repeating([
                "That makes complete sense — when your energy is that low, even small tasks take extra effort. Do you have a chance to rest a bit later today, or do you still have things you need to get through?",
                "Got it. When you're running on empty like that, it's really hard to push through. What is the main thing you need to get done today?",
            ], plan.previous_bot_replies)
        if prior == "exams_study":
            return _pick_non_repeating([
                "That's a really common place to be during exam season, and it makes sense that the pressure feels heavy right now. Would it help to pick just one small topic to start with today so it feels less overwhelming?",
                "I hear you — when there's still a lot left to cover, just getting started is often the hardest part. How much time do you have before your next exam?",
            ], plan.previous_bot_replies)
        return _pick_non_repeating([
            "Thank you for sharing that with me — it makes sense why that's been weighing on you. How is it affecting the rest of your day right now?",
            "I hear you. When things feel like that, what usually helps you feel even slightly more grounded?",
        ], plan.previous_bot_replies)

    # 5. User says "I can't explain" / "I don't know why"
    if reading.intent == "hard_to_explain":
        topic = plan.active_topic or plan.linked_prior_topic
        addr = f"{name}, you" if name else "You"
        if topic in ("nightmares", "sleep"):
            return _pick_non_repeating([
                f"{addr} don't have to put the dreams or that uncomfortable night-time feeling into words right now. When it happens, does it help more to distract yourself for a bit, or to stay somewhere quiet until your body settles?",
                "That is completely okay — nightmares and night-time unease are often felt more in the body than in clear thoughts. Have these nights been happening often lately?",
            ], plan.previous_bot_replies)
        if topic == "unnamed_anxiety":
            return _pick_non_repeating([
                f"{addr} don't need to have a neat explanation for why you feel anxious. Where do you notice that tension most — in your chest, your thoughts racing, or feeling restless?",
                "Sometimes anxiety shows up without a clear label attached to it, and that's okay. Would it help to start with when today you first noticed that uneasy feeling?",
            ], plan.previous_bot_replies)
        return _pick_non_repeating([
            f"{addr} don't have to explain it all at once — we can take it one small piece at a time. Would it be easier to start with how your day went, or how you're feeling physically right now?",
            "That is completely okay; some feelings are genuinely hard to put into words. No pressure at all — is it more of a tired, heavy feeling, or more of a tense, restless one?",
        ], plan.previous_bot_replies)

    # 6. Brief acknowledgement ("ok", "okay", "yes", "no", "nothing really", "thanks")
    if reading.intent == "brief_ack":
        low = reading.cleaned_text.lower()
        if "thank" in low or low == "ty":
            return _pick_non_repeating([
                "You're very welcome. Take your time — I'm right here whenever you want to share more.",
                "Anytime. Is there anything else on your mind that you'd like to talk through?",
            ], plan.previous_bot_replies)
        if low.startswith("no") or "nothing" in low:
            return _pick_non_repeating([
                "That's completely okay — sometimes there isn't a single clear cause. Would you like to just take things easy here, or talk about how your day is going?",
                "No problem at all. We don't have to force an answer — what would feel most helpful for you right now?",
            ], plan.previous_bot_replies)
        topic = plan.active_topic or plan.linked_prior_topic
        if topic in ("nightmares", "sleep"):
            return _pick_non_repeating([
                "We can go at whatever pace feels comfortable for you. Before you try to sleep tonight, is there anything soothing you usually like to do to wind down?",
                "Take your time. When nights feel uncomfortable like that, even small things like a dim light or slow breathing can help a little — would you like to try a simple grounding exercise together?",
            ], plan.previous_bot_replies)
        return _pick_non_repeating([
            "Take your time — there is no rush at all. Whenever you're ready, tell me what's on your mind.",
            "I'm right here with you. Would you like to keep talking about how today has been going, or try a short calming exercise together?",
        ], plan.previous_bot_replies)

    # 7. User is asking for advice / help
    if reading.intent == "asking_help":
        topic = plan.active_topic or plan.linked_prior_topic
        if topic in ("nightmares", "sleep"):
            return _pick_non_repeating([
                "When scary dreams or night-time anxiety make it hard to rest, it helps to give your nervous system a gentle reset before bed — like stepping away from screens, keeping a soft light on, and doing slow 4-second breaths. If you wake up from a bad dream, grounding yourself by naming 5 things you can see in the room can also help you feel safe again. Would you like to walk through a quick bedtime grounding routine?",
                "One practical step for difficult nights is creating a short wind-down buffer — writing down any racing thoughts on paper before bed so your mind doesn't feel it has to hold onto them overnight. Which part of the night is hardest for you right now: falling asleep, or waking up from dreams?",
            ], plan.previous_bot_replies)
        if topic == "tired_fatigue":
            return _pick_non_repeating([
                "When you're feeling really tired today, the kindest thing you can do is lower the bar to just the essentials — drink some water, step away from screens for 10 minutes if you can, and let non-urgent tasks wait. Do you have anything you must finish today, or can you give yourself some rest?",
                "If your energy is running on empty today, try pacing yourself in short 15-minute steps with rest in between rather than pushing through everything at once. Did you get very little sleep last night?",
            ], plan.previous_bot_replies)
        if topic in ("exams_study", "concentration"):
            return _pick_non_repeating([
                "Here are a few practical ways to study with much less stress:\n• **Start with a 15-minute micro-session** — pick just one small topic or page so starting doesn't feel overwhelming.\n• **Use the 25/5 Pomodoro rhythm** — 25 minutes of focused study followed by a true 5-minute break away from your desk.\n• **Focus on high-weight topics first** — cover the core concepts before worrying about every detail.\n• **Write a realistic 'done for today' list** — limit it to 2 or 3 achievable tasks so you can rest without guilt.\n\nWhich subject or topic feels like the best place to start today?",
                "When exam pressure makes it hard to concentrate, breaking study time into short 20-minute blocks with a single small goal takes a lot of the overwhelm away. Which subject or exam is feeling the heaviest right now?",
            ], plan.previous_bot_replies)
        return _pick_non_repeating([
            "I'd really like to help you work through this step by step. Tell me a little about what feels most urgent or draining right now, and we can look at it together.",
            "We can definitely tackle this together. What is the main thing weighing on you today?",
        ], plan.previous_bot_replies)

    # 8. Positive check-in
    if reading.intent == "positive_update":
        return _pick_non_repeating([
            f"{intro_prefix}I'm really glad to hear you're doing okay today. Has something in particular been helping things feel steadier lately?",
            f"{intro_prefix}It's good to hear things are feeling alright today. What has been the best part of your week so far?",
        ], plan.previous_bot_replies)

    # 9. Topic-specific responses
    topic = plan.active_topic
    prior = plan.linked_prior_topic

    # Screening test / PHQ-9 / GAD-7 check-in (NOT academic exams!)
    if topic == "screening_checkin":
        if prior == "tired_fatigue" or "tired_fatigue" in reading.current_topics:
            return _pick_non_repeating([
                f"{intro_prefix}You can take the PHQ-9 or GAD-7 screening check-in right here whenever you're ready — just open the **Screening** tab at the top (or click **Take a screening** on the left). Since you're feeling tired today, you can switch it to **One at a time** mode so it feels light and easy to answer.",
                f"{intro_prefix}If you'd like to do the screening test now, click **Screening** in the top bar. It only has 9 short questions for PHQ-9 (or 7 for GAD-7), and your results will show up immediately on your dashboard.",
            ], plan.previous_bot_replies)
        return _pick_non_repeating([
            f"{intro_prefix}You can take the PHQ-9 (depression) or GAD-7 (anxiety) screening right here anytime — just click **Screening** in the top navigation bar or **Take a screening** on the left. Would you like to start with PHQ-9 or GAD-7?",
            f"{intro_prefix}The screening check-in is ready whenever you are — open the **Screening** tab at the top to answer the PHQ-9 or GAD-7 questions, and we can talk through your results here afterwards if you'd like.",
        ], plan.previous_bot_replies)

    # Everyday tiredness / fatigue ("i am feeling very tired today")
    if topic == "tired_fatigue":
        if "today" in reading.cleaned_text.lower():
            return _pick_non_repeating([
                f"{intro_prefix}Feeling that tired today can make even simple things feel like an uphill climb. Did you not get much sleep last night, or has today just been taking a lot out of you?",
                f"{intro_prefix}I'm sorry you're feeling so drained today. Did this tiredness start as soon as you woke up this morning, or did it build up during the day?",
            ], plan.previous_bot_replies)
        return _pick_non_repeating([
            f"{intro_prefix}Being that tired really wears on both your body and your mood. Has it been hard to get proper rest lately, or have you been under a lot of pressure?",
            f"{intro_prefix}Feeling exhausted takes a toll on everything you do. How long have you been running on low energy like this?",
        ], plan.previous_bot_replies)

    if topic == "nightmares":
        return _pick_non_repeating([
            f"{intro_prefix}Feeling uncomfortable at night and having scary dreams can leave you exhausted and on edge even after you wake up. Have these nightmares been happening for a while, or did they start recently?",
            f"{intro_prefix}Waking up from scary dreams is really unsettling, and it makes sense that bedtime starts to feel uncomfortable. Do the dreams seem connected to stress from the day, or do they come out of nowhere?",
            f"{intro_prefix}Nightmares can make it hard for your body to feel safe enough to rest. When you wake up from one, how long does it usually take before you feel settled again?",
        ], plan.previous_bot_replies)

    if topic == "sleep":
        if prior in ("exams_study", "work_burnout", "rough_period"):
            return _pick_non_repeating([
                f"{intro_prefix}Not getting enough rest makes daytime stress even harder to carry. Is your mind racing when you try to fall asleep, or are you waking up during the night?",
                f"{intro_prefix}When you've been under pressure, nighttime is often when all those thoughts catch up with you. What tends to run through your mind when you're lying awake?",
            ], plan.previous_bot_replies)
        return _pick_non_repeating([
            f"{intro_prefix}Lying awake when your brain won't switch off is really exhausting. Is your mind replaying things from the day, or worrying about what's ahead tomorrow?",
            f"{intro_prefix}Trouble sleeping takes a real toll on your energy and mood. Does it feel harder to fall asleep initially, or to stay asleep through the night?",
        ], plan.previous_bot_replies)

    if topic == "concentration":
        if prior == "exams_study" or "exams_study" in reading.current_topics:
            return _pick_non_repeating([
                f"{intro_prefix}Is the difficulty concentrating mainly happening when you sit down to study for your exams, or is it showing up throughout the day?",
                f"{intro_prefix}It's very common for concentration to drop when exam pressure builds up. Do you find your mind wandering to worry about results, or feeling too tired to take the material in?",
            ], plan.previous_bot_replies)
        return _pick_non_repeating([
            f"{intro_prefix}Struggling to concentrate can be really frustrating, especially when you have things you need to get done. When did you first notice it getting harder to focus?",
            f"{intro_prefix}When your mind has a lot on it, focusing on a single task becomes much harder. Is it mental fatigue or racing thoughts that seem to pull your attention away?",
        ], plan.previous_bot_replies)

    if topic == "exams_study":
        low = reading.cleaned_text.lower()
        if any(p in low for p in ("not studied", "haven't studied", "havent studied", "didn't study", "didnt study", "nothing studied", "zero prep", "not started")):
            return _pick_non_repeating([
                f"{intro_prefix}Not having started studying yet is a very common spot to be in when exams feel overwhelming, and the guilt often makes it even harder to open the book. Instead of thinking about the whole syllabus, what is one single chapter or topic you could look at for just 15 minutes today?",
                f"{intro_prefix}It's completely understandable to freeze up when there's a lot to study. You still have time to make meaningful progress if we break it down — how many days do you have before the exam, and which subject is first?",
            ], plan.previous_bot_replies)
        return _pick_non_repeating([
            f"{intro_prefix}That sounds stressful, especially with exams approaching. Is it the workload itself or the pressure of performing well that's bothering you most?",
            f"{intro_prefix}Preparing for university examinations can put a lot of pressure on you. How is your preparation going so far, and which part feels most overwhelming?",
        ], plan.previous_bot_replies)

    if topic == "friends_social":
        if prior == "rough_period" or "rough_period" in reading.current_topics:
            return _pick_non_repeating([
                f"{intro_prefix}Being ignored by a friend on top of an already rough day makes everything feel much heavier. Did something happen between the two of you, or did they pull away unexpectedly?",
                f"{intro_prefix}When you're already having a hard day, feeling shut out by a friend really hurts. Have you been able to ask them what's going on, or are you giving it some space?",
            ], plan.previous_bot_replies)
        return _pick_non_repeating([
            f"{intro_prefix}Feeling ignored or distanced by a friend is genuinely painful. Did this happen suddenly today, or has there been tension building for a while?",
            f"{intro_prefix}Relationships with friends matter a lot, so it's completely understandable that this is weighing on you. What happened between you two?",
        ], plan.previous_bot_replies)

    if topic == "rough_period":
        return _pick_non_repeating([
            f"{intro_prefix}I'm sorry this week has been so rough on you — especially when it's hard to pinpoint a single reason why. Has it felt like a buildup of lots of small things, or a general heavy feeling all week?",
            f"{intro_prefix}Having a terrible day really drains you. Was there a particular moment today that hit the hardest, or did everything just pile up at once?",
        ], plan.previous_bot_replies)

    if topic == "unnamed_anxiety":
        return _pick_non_repeating([
            f"{intro_prefix}Feeling anxious without being able to name the cause can be especially unsettling. Did that uneasy feeling come on suddenly today, or has it been lingering in the background?",
            f"{intro_prefix}It sounds like your mind and body have been carrying a lot of tension lately. When does that anxious feeling seem to peak during your day?",
        ], plan.previous_bot_replies)

    if topic == "work_burnout":
        return _pick_non_repeating([
            f"{intro_prefix}Carrying heavy work pressure day after day can leave you feeling completely burned out. Is it the sheer amount of work, or feeling like you can't switch off from it?",
            f"{intro_prefix}That sounds like a lot of pressure to be dealing with at work. What part of your workload has been weighing on you the most?",
        ], plan.previous_bot_replies)

    if topic == "family_home":
        return _pick_non_repeating([
            f"{intro_prefix}Tension or pressure around family can feel especially hard because it's so close to home. Would you like to share a bit about what's been happening?",
            f"{intro_prefix}Family situations can carry a lot of emotional weight. How has this been affecting you day to day?",
        ], plan.previous_bot_replies)

    if topic == "low_mood":
        return _pick_non_repeating([
            f"{intro_prefix}It sounds like you've been feeling really down lately. Did something specific happen to bring this on, or has it crept up gradually?",
            f"{intro_prefix}I'm really glad you're talking about this instead of carrying it all by yourself. What has been the hardest part of today for you?",
        ], plan.previous_bot_replies)

    # 10. Occupation shared without name
    if reading.introduced_facts.get("occupation"):
        occ_val = reading.introduced_facts["occupation"]
        if name:
            return f"Thanks for sharing that, {name}. How have things been going for you as a {occ_val} lately?"
        return f"Thanks for sharing that. How have things been going for you as a {occ_val} lately?"

    # 11. General conversational reflection referencing the user's message
    return _pick_non_repeating([
        f"{intro_prefix}I hear you. What part of that has been on your mind the most today?",
        f"{intro_prefix}Thanks for telling me. How long has this been going on, and how is it affecting your day?",
        f"{intro_prefix}It sounds like there's quite a bit on your plate right now. Which part feels most important to talk through first?",
    ], plan.previous_bot_replies)
