"""
engine.py — phishing-detection logic (Organs 1-3).

NO streamlit imports here. Every function is pure Python plus one
injected LLM-calling callable, so all of it is unit-testable in
isolation with a fake/mock LLM function (see verify.py).

The tool ADVISES ONLY. It never claims to take action on the user's
behalf — every "safe_next_action" / "tell" is phrased for a human to
act on themselves.

---------------------------------------------------------------------
JSON CONTRACTS
---------------------------------------------------------------------

analyze_message(text, channel) -> dict
    {
      "label": "Safe" | "Suspicious" | "High Risk",
      "risk_score": int 0-100,
      "confidence": int 0-100,
      "channel": "email" | "sms" | "whatsapp",
      "flags": [
        {
          "phrase": str,        # verbatim substring of `text`
          "category": "urgency" | "payment" | "link" | "authority"
                       | "reward" | "other",
          "severity": "low" | "medium" | "high",
          "why": str,           # one line
        },
        ...
      ],
      "safe_next_action": str,  # one concrete, human-in-control action
    }
    On any failure (LLM error, unparseable JSON, empty input) returns a
    safe fallback dict of the SAME shape, plus "_fallback": True and
    "_error": str, so the demo never crashes.

build_teach_layer(analysis, text) -> dict
    {
      "highlighted_flags": [
        {..same fields as a flag.., "start": int, "end": int},
        ...
      ],  # only flags whose phrase resolves to a real span in `text`;
          # anything that can't be located is skipped gracefully
      "teach_tips": [str, ...],  # one lesson per distinct flag category
    }

generate_drill(original_message, channel, n=3) -> dict
    {
      "drill": [
        {"message": str, "is_scam": bool, "tell": str},
        ... (n items)
      ]
    }
    On failure, falls back to n items sourced from grounding.MOCK_MESSAGES
    for the given channel, tagged "_fallback": True.

score_drill(answers, drill) -> dict
    {
      "correct_count": int,
      "total": int,
      "feedback": [
        {"message": str, "your_answer": bool|None, "correct_answer": bool,
         "is_correct": bool, "tell": str},
        ...
      ]
    }
---------------------------------------------------------------------
"""

import json
import re
from typing import Callable, Optional

from grounding import CHANNEL_BIASES, INDIA_RED_FLAGS, MOCK_MESSAGES

# An LlmFn takes (system_prompt, user_prompt) and returns the model's raw
# text response. app.py injects one that reuses the scaffold's existing
# multi-provider _dispatch() — engine.py never talks to a provider itself.
LlmFn = Callable[[str, str], str]

VALID_CHANNELS = {"email", "sms", "whatsapp"}
VALID_LABELS = {"Safe", "Suspicious", "High Risk"}
VALID_CATEGORIES = {"urgency", "payment", "link", "authority", "reward", "other"}
VALID_SEVERITIES = {"low", "medium", "high"}

_llm_fn: Optional[LlmFn] = None


def set_llm_fn(fn: LlmFn) -> None:
    """Inject the LLM caller (called once by app.py at startup)."""
    global _llm_fn
    _llm_fn = fn


def _call(system_prompt: str, user_prompt: str) -> str:
    if _llm_fn is None:
        raise RuntimeError(
            "engine.set_llm_fn(...) must be called before use — inject an "
            "(system_prompt, user_prompt) -> str callable."
        )
    return _llm_fn(system_prompt, user_prompt)


# ---------------------------------------------------------------------------
# Robust JSON extraction — strips ``` fences, tolerates surrounding prose.
# ---------------------------------------------------------------------------
def _extract_json(raw: Optional[str]) -> Optional[dict]:
    if not raw:
        return None
    text = raw.strip()

    fence_match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.DOTALL)
    if fence_match:
        text = fence_match.group(1).strip()
    else:
        text = re.sub(r"^```(?:json)?", "", text).strip()
        text = re.sub(r"```$", "", text).strip()

    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass

    first, last = text.find("{"), text.rfind("}")
    if first != -1 and last != -1 and last > first:
        try:
            parsed = json.loads(text[first : last + 1])
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def _find_span(haystack: str, phrase: str) -> Optional[tuple]:
    """Locate `phrase` verbatim in `haystack`. Falls back to a
    case-insensitive search for minor LLM formatting drift; the returned
    span always slices out a REAL substring of `haystack` either way."""
    if not phrase:
        return None
    idx = haystack.find(phrase)
    if idx != -1:
        return (idx, idx + len(phrase))
    idx = haystack.lower().find(phrase.lower())
    if idx != -1:
        return (idx, idx + len(phrase))
    return None


def _clamp_int(value, lo: int = 0, hi: int = 100, default: int = 50) -> int:
    try:
        value = int(round(float(value)))
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, value))


def _fallback_analysis(channel: str, error_note: str = "") -> dict:
    return {
        "label": "Suspicious",
        "risk_score": 50,
        "confidence": 0,
        "channel": channel,
        "flags": [],
        "safe_next_action": (
            "Automated analysis could not complete — do not click any "
            "links or share codes. Verify independently via the "
            "organisation's official website or helpline before acting."
        ),
        "_fallback": True,
        "_error": error_note,
    }


def _sanitize_analysis(parsed: dict, channel: str, text: str) -> dict:
    label = parsed.get("label")
    if label not in VALID_LABELS:
        label = "Suspicious"

    risk_score = _clamp_int(parsed.get("risk_score"), default=50)
    confidence = _clamp_int(parsed.get("confidence"), default=40)

    flags = []
    raw_flags = parsed.get("flags")
    if isinstance(raw_flags, list):
        for f in raw_flags:
            if not isinstance(f, dict):
                continue
            phrase = str(f.get("phrase", "")).strip()
            if _find_span(text, phrase) is None:
                continue  # never surface a flag that isn't really in the text
            category = f.get("category")
            if category not in VALID_CATEGORIES:
                category = "other"
            severity = f.get("severity")
            if severity not in VALID_SEVERITIES:
                severity = "medium"
            why = str(f.get("why", "")).strip() or (
                "This pattern is commonly used in scam messages."
            )
            flags.append(
                {"phrase": phrase, "category": category, "severity": severity, "why": why}
            )

    safe_next_action = str(parsed.get("safe_next_action", "")).strip() or (
        "Do not click any links or share codes. Verify independently via "
        "the organisation's official website or helpline."
    )

    return {
        "label": label,
        "risk_score": risk_score,
        "confidence": confidence,
        "channel": channel,
        "flags": flags,
        "safe_next_action": safe_next_action,
    }


def build_detect_system_prompt(channel: str) -> str:
    bias = CHANNEL_BIASES.get(channel, CHANNEL_BIASES["sms"])
    rules_text = "\n".join(f"- {rule}" for rule in INDIA_RED_FLAGS)
    return f"""You are a phishing/scam detector helping Indian students recognise \
scam messages. You ADVISE ONLY — a human always makes the final decision. \
Never claim to take any action yourself (no "I have blocked/reported/deleted...").

Channel: {channel}
{bias['note']}

India-first red flags to check for:
{rules_text}

Respond with STRICT JSON ONLY. No markdown code fences, no commentary \
before or after. Exactly this shape:
{{
  "label": "Safe" | "Suspicious" | "High Risk",
  "risk_score": <integer 0-100>,
  "confidence": <integer 0-100>,
  "channel": "{channel}",
  "flags": [
    {{"phrase": "<EXACT verbatim substring copied character-for-character \
from the message>", "category": "urgency"|"payment"|"link"|"authority"|"reward"|"other", \
"severity": "low"|"medium"|"high", "why": "<one line>"}}
  ],
  "safe_next_action": "<one concrete action the human can take; never \
instructs the tool to act automatically>"
}}

Rules:
- "phrase" MUST be copied exactly from the message, character for \
character, including punctuation and case — do not paraphrase or translate it.
- Only include flags for patterns that are actually present in the message.
- If the message is safe, return an empty "flags" list and a "Safe" label.
- Output nothing except the JSON object."""


def analyze_message(text: str, channel: str, llm_fn: Optional[LlmFn] = None) -> dict:
    """ORGAN 1 — DETECT."""
    channel = (channel or "").strip().lower()
    if channel not in VALID_CHANNELS:
        channel = "sms"

    text = (text or "").strip()
    if not text:
        return _fallback_analysis(channel, "empty message")

    caller = llm_fn if llm_fn is not None else _call
    system_prompt = build_detect_system_prompt(channel)
    try:
        raw = caller(system_prompt, text)
    except Exception as e:  # LLM/network failure — never crash the demo
        return _fallback_analysis(channel, f"llm call raised: {e}")

    parsed = _extract_json(raw)
    if parsed is None:
        return _fallback_analysis(channel, "could not parse JSON from model output")

    return _sanitize_analysis(parsed, channel, text)


# ---------------------------------------------------------------------------
# ORGAN 2 — EXPLAIN & TEACH
# ---------------------------------------------------------------------------
TEACH_LESSONS = {
    "urgency": (
        "Next time look for artificial time pressure like '{phrase}' — "
        "scammers use it to stop you thinking clearly before you verify."
    ),
    "payment": (
        "Next time look for a sudden payment/UPI demand like '{phrase}' — "
        "scammers use it to extract money before you can double-check."
    ),
    "link": (
        "Next time look for unfamiliar or shortened links like '{phrase}' "
        "— scammers use them to send you to a fake look-alike page."
    ),
    "authority": (
        "Next time look for claimed authority like '{phrase}' — scammers "
        "impersonate banks/govt bodies to borrow their trust."
    ),
    "reward": (
        "Next time look for too-good-to-be-true rewards like '{phrase}' — "
        "scammers use greed to override your caution."
    ),
    "other": (
        "Next time look closely at phrasing like '{phrase}' — it doesn't "
        "match how the real organisation would normally write to you."
    ),
}


def _teach_tip_for(category: str, phrase: str) -> str:
    template = TEACH_LESSONS.get(category, TEACH_LESSONS["other"])
    short_phrase = phrase if len(phrase) <= 40 else phrase[:37] + "..."
    return template.format(phrase=short_phrase)


def build_teach_layer(analysis: dict, text: str) -> dict:
    """ORGAN 2 — EXPLAIN & TEACH."""
    flags = analysis.get("flags", []) if isinstance(analysis, dict) else []
    text = text or ""

    highlighted = []
    for f in flags:
        if not isinstance(f, dict):
            continue
        phrase = f.get("phrase", "")
        span = _find_span(text, phrase)
        if span is None:
            continue  # skip gracefully — never crash or highlight a fake span
        start, end = span
        highlighted.append(
            {
                "phrase": phrase,
                "category": f.get("category", "other"),
                "severity": f.get("severity", "medium"),
                "why": f.get("why", ""),
                "start": start,
                "end": end,
            }
        )
    highlighted.sort(key=lambda h: h["start"])

    teach_tips = []
    seen_categories = set()
    for h in highlighted:
        if h["category"] in seen_categories:
            continue
        seen_categories.add(h["category"])
        teach_tips.append(_teach_tip_for(h["category"], h["phrase"]))

    if not teach_tips:
        teach_tips.append(
            "This message didn't trigger any known red flags — but always "
            "verify unexpected payment or login requests through an "
            "official channel before acting."
        )

    return {"highlighted_flags": highlighted, "teach_tips": teach_tips}


# ---------------------------------------------------------------------------
# ORGAN 3 — IMMUNIZE
# ---------------------------------------------------------------------------
DRILL_SYSTEM_PROMPT_TEMPLATE = """You are creating a short training drill so \
students learn to spot {channel} phishing scams in India, based on the same \
scam pattern as the reference message below.

Reference message (for pattern inspiration only — do not repeat it verbatim):
---
{original}
---

Create exactly {n} SHORT new {channel} messages:
- A shuffled mix of brand-new SCAM variants of the SAME underlying con \
(different wording/amounts/names, same trick) and safe lookalike messages \
that use similar topics/wording but have no red flags.
- Keep each message under ~35 words.
- Everything must be synthetic/mock only — no real OTPs, passwords, bank \
details, or personal data.

Respond with STRICT JSON ONLY, no markdown fences, exactly this shape:
{{
  "drill": [
    {{"message": "<short message>", "is_scam": true|false, "tell": "<the \
single flag to notice if it's a scam, or the reassuring sign if it's safe>"}}
  ]
}}
Return exactly {n} items."""


def _fallback_drill(channel: str, n: int, error_note: str = "") -> dict:
    matching = [m for m in MOCK_MESSAGES if m["channel"] == channel]
    others = [m for m in MOCK_MESSAGES if m["channel"] != channel]
    pool = (matching + others) or MOCK_MESSAGES
    chosen = pool[: max(1, n)]
    drill = [
        {"message": m["text"], "is_scam": m["is_scam"], "tell": m["note"]}
        for m in chosen
    ]
    return {"drill": drill, "_fallback": True, "_error": error_note}


def generate_drill(
    original_message: str, channel: str, n: int = 3, llm_fn: Optional[LlmFn] = None
) -> dict:
    """ORGAN 3 — IMMUNIZE (drill generation)."""
    channel = (channel or "").strip().lower()
    if channel not in VALID_CHANNELS:
        channel = "sms"
    try:
        n = max(1, min(int(n), 6))
    except (TypeError, ValueError):
        n = 3

    caller = llm_fn if llm_fn is not None else _call
    system_prompt = DRILL_SYSTEM_PROMPT_TEMPLATE.format(
        channel=channel, original=original_message or "(no message provided)", n=n
    )
    try:
        raw = caller(system_prompt, "Generate the drill now.")
    except Exception as e:
        return _fallback_drill(channel, n, f"llm call raised: {e}")

    parsed = _extract_json(raw)
    if parsed is None:
        return _fallback_drill(channel, n, "could not parse JSON from model output")

    raw_drill = parsed.get("drill")
    if not isinstance(raw_drill, list) or not raw_drill:
        return _fallback_drill(channel, n, "model returned no drill items")

    sanitized = []
    for item in raw_drill:
        if not isinstance(item, dict):
            continue
        message = str(item.get("message", "")).strip()
        is_scam = item.get("is_scam")
        if not message or not isinstance(is_scam, bool):
            continue
        tell = str(item.get("tell", "")).strip() or (
            "Look closely for urgency, payment demands, or suspicious links."
        )
        sanitized.append({"message": message, "is_scam": is_scam, "tell": tell})

    if not sanitized:
        return _fallback_drill(channel, n, "no valid drill items after sanitizing")

    return {"drill": sanitized}


def score_drill(answers: list, drill: dict) -> dict:
    """ORGAN 3 — IMMUNIZE (scoring)."""
    items = drill.get("drill", []) if isinstance(drill, dict) else []
    feedback = []
    correct_count = 0

    for i, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        correct_answer = bool(item.get("is_scam"))
        user_answer = bool(answers[i]) if i < len(answers) and answers[i] is not None else None
        is_correct = user_answer is not None and user_answer == correct_answer
        if is_correct:
            correct_count += 1
        feedback.append(
            {
                "message": item.get("message", ""),
                "your_answer": user_answer,
                "correct_answer": correct_answer,
                "is_correct": is_correct,
                "tell": item.get("tell", ""),
            }
        )

    return {"correct_count": correct_count, "total": len(items), "feedback": feedback}
