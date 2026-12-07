"""
MindCare AI — Profile & Personal-Context Service

Extracts a small amount of *explicitly stated* personal context from chat
messages (a first name, a coarse occupation) and manages the user-controlled
memory that lets the assistant use it in later conversations.

Principles
──────────
• Evidence, not inference. A name is only captured from an explicit
  self-introduction ("my name is X", "I'm X", "call me X" …). We never guess a
  name from the account, the email, or tone.
• Conservative by design. When a phrase is ambiguous ("I am stressed" vs
  "I am Anuj") we prefer a missed name over a wrong one.
• Data minimisation. Only a first name and a coarse occupation are stored.
  Health information, diagnoses and other sensitive details are never extracted.
• User control. `memory_enabled` is the privacy switch. When it is off nothing
  is persisted and anything already stored is erased. The user can also edit or
  forget what is remembered at any time.

This module is pure Python except for the functions that take a `db` session,
so the extraction logic is easy to unit-test.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

from sqlalchemy.orm import Session

from backend.database import repository as repo

# ══════════════════════════════════════════════════════════════════════════════
# Name extraction
# ══════════════════════════════════════════════════════════════════════════════

# One name-like token. The trailing look-ahead stops us matching the front of a
# longer word or a possessive ("Anuj's friend" must not yield "Anuj").
_TOKEN = r"([A-Za-z][A-Za-z'’\-]{1,29})(?![A-Za-z'’\-])"

# Strong, deliberate introductions — lowercase names are accepted.
_EXPLICIT = re.compile(r"\bmy\s+name(?:\s+is|'s|’s)\s+" + _TOKEN, re.IGNORECASE)
_NAMED = re.compile(r"\b(?:i\s+am|i'm|i’m|im|iam)\s+(?:called|named)\s+" + _TOKEN, re.IGNORECASE)

# "call me X" family — accepted when capitalised, or in a very short message.
_CALL_ME = re.compile(
    r"\b(?:(?:you|u)\s+can\s+|please\s+|just\s+|people\s+(?:\w+\s+)?|everyone\s+|friends\s+)?call\s+me\s+"
    + _TOKEN,
    re.IGNORECASE,
)

# "I am X" / "I'm X" / "iam X" — genuinely ambiguous ("I am tired"), so the strictest rules.
_I_AM = re.compile(r"\b(?:i\s+am|i'm|i’m|im|iam)\s+" + _TOKEN, re.IGNORECASE)

# A message that is *only* a greeting plus an introduction ("hi, i am anuj", "hello iam anuj").
_GREETING_INTRO = re.compile(
    r"^\s*(?:(?:hi|hii+|hello|hey|heya|hiya|namaste|good\s+(?:morning|afternoon|evening))\b[\s,.!:-]*)?"
    r"(?:i\s+am|i'm|i’m|im|iam)\s+[A-Za-z][A-Za-z'’\-]{1,29}\s*[.!]*\s*$",
    re.IGNORECASE,
)

# Words that can follow "I am" / "my name is" but are NOT names.
_NOT_NAMES = frozenset("""
a an the so very really not no just also still feeling going trying having being getting here there
fine ok okay good bad great well sad happy tired anxious stressed worried depressed lonely angry upset
scared afraid nervous overwhelmed exhausted confused lost alone sick ill unwell hurt hopeless numb bored
busy free ready sure sorry glad grateful stuck struggling worthless useless broken drained down low blue
student teacher doctor engineer worker currently now today tonight new old young male female man woman boy
girl human bot ai someone nobody everyone anyone anything nothing something me myself you he she it we they
my your his her our their this that these those what who when where why how if but and or to in on at of
for from with about as by up out off into over under back again always never sometimes often usually too
quite kind sort bit little much many more most less least even only almost nearly already yet wanting
needing thinking doing done gone around trying looking waiting working studying preparing taking sleeping
crazy stupid dumb lazy weird mad insane idiot fool loser later maybe sure still unable able afraid
currently probably honestly basically actually literally definitely
sleepy hungry thirsty cold hot weak strong calm relaxed excited frustrated annoyed irritated disappointed
hopeful positive negative different same similar comfortable uncomfortable pregnant married single
independent responsible optimistic pessimistic emotional sensitive shy quiet curious cautious worn
""".split())

# For the ambiguous "I am X" pattern only: adjectives/participles are almost never names.
_NON_NAME_SUFFIXES = ("ing", "ed", "ly", "ous", "ful", "less", "ish", "ive", "able", "ible", "ness")


def _is_plausible_name(token: str) -> bool:
    t = token.strip("'’-")
    if not (2 <= len(t) <= 30):
        return False
    if t.lower() in _NOT_NAMES:
        return False
    if re.search(r"['’]s$", t, re.IGNORECASE):   # possessive: "Anuj's friend" is not a self-introduction
        return False
    return bool(re.fullmatch(r"[A-Za-z][A-Za-z'’\-]*", t))


def _normalise_name(token: str) -> str:
    """Anuj / anuj / ANUJ → Anuj ; mary-ann → Mary-Ann ; keeps o'neil → O'Neil."""
    token = token.strip("'’-")
    if token.islower() or token.isupper():
        parts = re.split(r"(['’\-])", token)
        return "".join(p.capitalize() if p not in ("'", "’", "-") else p for p in parts)
    return token


def validate_name(candidate: str) -> Optional[str]:
    """Validate a user-supplied name (e.g. from the profile editor). Returns a clean name or None."""
    candidate = (candidate or "").strip()
    first = candidate.split()[0] if candidate.split() else ""
    return _normalise_name(first) if _is_plausible_name(first) else None


def extract_name(text: str) -> Optional[str]:
    """
    Return the user's first name if the message contains an explicit self-introduction,
    otherwise None.

    Recognised: "My name is Anuj" · "I am Anuj" · "I'm Anuj" · "You can call me Anuj" ·
                "People call me Anuj" · "I am called Anuj".
    Not recognised (on purpose): "I am stressed", "I am a university student",
                "I'm having trouble sleeping", "I am not Anuj".
    """
    if not text or not text.strip():
        return None
    text = text.strip()
    word_count = len(text.split())

    # 1. Deliberate introductions
    for pattern in (_EXPLICIT, _NAMED):
        m = pattern.search(text)
        if m and _is_plausible_name(m.group(1)):
            return _normalise_name(m.group(1))

    # 2. "call me X" — capitalised, or a very short message
    m = _CALL_ME.search(text)
    if m and _is_plausible_name(m.group(1)):
        token = m.group(1)
        if token[0].isupper() or word_count <= 5:
            return _normalise_name(token)

    # 3. "I am X" — strictest. Must look like a name, not a feeling/state.
    for m in _I_AM.finditer(text):
        token = m.group(1)
        if not _is_plausible_name(token):
            continue
        if token.lower().endswith(_NON_NAME_SUFFIXES):
            continue
        if token[0].isupper() or _GREETING_INTRO.match(text):
            # A capitalised word right after "I am" at the start of a sentence is only
            # accepted if it is not the very first word of the message being an ordinary
            # word — _NOT_NAMES already screens those.
            return _normalise_name(token)

    return None


# ══════════════════════════════════════════════════════════════════════════════
# Coarse occupation extraction (explicit statements only)
# ══════════════════════════════════════════════════════════════════════════════

_STUDENT = re.compile(
    r"\b(?:i(?:\s+am|'m|’m|m)|iam)\s+(?:currently\s+)?(?:a|an)\s+((?:[a-z]+\s+){0,3}student)\b",
    re.IGNORECASE,
)
_WORKS_AS = re.compile(
    r"\bi\s+work\s+as\s+(?:a|an)\s+([a-z]+(?:\s+(?!and\b|but\b|at\b|in\b|for\b|so\b)[a-z]+){0,2})",
    re.IGNORECASE,
)
_SENSITIVE_WORDS = frozenset(
    "depressed anxious suicidal sick ill patient diagnosed disorder addict addicted victim".split()
)


def extract_facts(text: str) -> dict[str, str]:
    """
    Extract coarse, non-sensitive background the user stated about themselves.
    Currently: {"occupation": "university student"} or {"occupation": "software engineer"}.
    Never extracts health information.
    """
    facts: dict[str, str] = {}
    if not text:
        return facts

    m = _STUDENT.search(text)
    if m:
        value = " ".join(m.group(1).lower().split())
        if not (set(value.split()) & _SENSITIVE_WORDS):
            facts["occupation"] = value
    else:
        m = _WORKS_AS.search(text)
        if m:
            value = " ".join(m.group(1).lower().split())
            if not (set(value.split()) & _SENSITIVE_WORDS):
                facts["occupation"] = value
    return facts


# ══════════════════════════════════════════════════════════════════════════════
# Conversation context handed to the LLM
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class UserContext:
    """Personal context available to the assistant for one turn."""
    name: Optional[str] = None
    facts: dict[str, str] = field(default_factory=dict)
    memory_enabled: bool = True
    earlier_summary: Optional[str] = None   # extractive digest of messages older than the window

    @property
    def occupation(self) -> Optional[str]:
        return self.facts.get("occupation")


def summarise_older_messages(older: list[dict], max_items: int = 8, max_chars: int = 140) -> Optional[str]:
    """
    Cheap, deterministic digest of messages that fell outside the context window.

    This is *extractive* (it quotes the user's own earlier words, truncated) — no extra
    LLM call and nothing is stored. It lets the assistant remember what the conversation
    was about even when it is longer than MAX_CONTEXT_MESSAGES.
    """
    user_lines = [m["content"].strip() for m in older if m.get("role") == "user" and m.get("content", "").strip()]
    if not user_lines:
        return None
    picked = user_lines[-max_items:]
    parts = [(ln[:max_chars].rstrip() + "…") if len(ln) > max_chars else ln for ln in picked]
    return " | ".join(parts)


def resolve_user_context(
    db: Session,
    user_id: int,
    session_history: list[dict],
    current_text: str,
    earlier_summary: Optional[str] = None,
) -> UserContext:
    """
    Decide what the assistant may know about the user for this turn.

    Name precedence:  (1) introduced in *this* message
                      (2) remembered profile name (only if memory is enabled)
                      (3) introduced earlier in *this* conversation
    Facts are merged the same way. When memory is disabled the profile is ignored,
    but details the user shared earlier in the same conversation still apply.
    """
    profile = repo.get_profile(db, user_id)
    memory_enabled = True if profile is None else profile.memory_enabled

    user_msgs = [m["content"] for m in session_history if m.get("role") == "user"]

    # Name
    name = extract_name(current_text)
    if not name and memory_enabled and profile and profile.preferred_name:
        name = profile.preferred_name
    if not name:
        for text in reversed(user_msgs):
            name = extract_name(text)
            if name:
                break
    if not name and memory_enabled:
        user = repo.get_user_by_id(db, user_id)
        if user and not user.is_guest and user.name:
            name = validate_name(user.name)

    # Facts (oldest → newest so newer statements win)
    facts: dict[str, str] = {}
    if memory_enabled and profile and profile.facts:
        facts.update(profile.facts)
    for text in user_msgs:
        facts.update(extract_facts(text))
    facts.update(extract_facts(current_text))

    return UserContext(name=name, facts=facts, memory_enabled=memory_enabled, earlier_summary=earlier_summary)


@dataclass
class RememberResult:
    name: Optional[str] = None            # a name was detected in the message
    name_saved: bool = False              # …and persisted to the profile
    facts: dict[str, str] = field(default_factory=dict)
    facts_saved: bool = False


def remember_from_message(db: Session, user_id: int, text: str) -> RememberResult:
    """
    Detect shareable details in `text` and persist them *only if the user's memory
    setting allows it*. Always returns what was detected so the current conversation
    can still use it.
    """
    result = RememberResult(name=extract_name(text), facts=extract_facts(text))
    if not result.name and not result.facts:
        return result

    profile = repo.get_or_create_profile(db, user_id)
    if not profile.memory_enabled:
        return result

    new_name = result.name if (result.name and result.name != profile.preferred_name) else None
    merged = dict(profile.facts or {})
    merged.update(result.facts)
    facts_changed = bool(result.facts) and merged != (profile.facts or {})

    if new_name or facts_changed:
        repo.update_profile(
            db, profile,
            preferred_name=new_name,
            facts=merged if facts_changed else None,
        )
    result.name_saved = bool(new_name)
    result.facts_saved = facts_changed
    return result


# ══════════════════════════════════════════════════════════════════════════════
# Privacy controls
# ══════════════════════════════════════════════════════════════════════════════

def get_profile_view(db: Session, user_id: int) -> dict:
    p = repo.get_profile(db, user_id)
    return {
        "preferred_name": p.preferred_name if p else None,
        "facts": dict(p.facts or {}) if p else {},
        "memory_enabled": True if p is None else p.memory_enabled,
    }


def set_memory_enabled(db: Session, user_id: int, enabled: bool) -> dict:
    """Turn memory on/off. Turning it OFF also erases what was stored (data minimisation)."""
    p = repo.get_or_create_profile(db, user_id)
    if enabled:
        repo.update_profile(db, p, memory_enabled=True)
    else:
        repo.update_profile(db, p, memory_enabled=False, clear_name=True, clear_facts=True)
    return get_profile_view(db, user_id)


def set_preferred_name(db: Session, user_id: int, name: str) -> Optional[dict]:
    """Let the user correct their remembered name. Returns None if the name is invalid."""
    clean = validate_name(name)
    if not clean:
        return None
    p = repo.get_or_create_profile(db, user_id)
    repo.update_profile(db, p, preferred_name=clean)
    return get_profile_view(db, user_id)


def forget(db: Session, user_id: int) -> dict:
    """Erase the remembered name and facts (keeps the on/off preference)."""
    p = repo.get_profile(db, user_id)
    if p:
        repo.update_profile(db, p, clear_name=True, clear_facts=True)
    return get_profile_view(db, user_id)
