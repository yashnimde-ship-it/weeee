"""
verify.py — standalone verification for the phishing-detection organs
(engine.py + grounding.py). No streamlit required.

Run with:
    venv/Scripts/python.exe verify.py     (Windows)
    venv/bin/python verify.py             (macOS/Linux)

Exercises analyze_message / build_teach_layer / generate_drill /
score_drill against the REAL configured Groq model, plus a deliberately
malformed fake LLM response to prove the fallback path never crashes.
Prints a [check | expected | actual | pass?] table and exits 0/1.
"""

import os
import sys

from dotenv import load_dotenv

# Windows terminals often default to cp1252, which can't print ₹ or emoji.
# Force UTF-8 on stdout so the report never crashes on encoding.
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

load_dotenv()

import engine
import grounding

BRIEF_EXAMPLE = (
    "Pay ₹500 today to confirm your scholarship eligibility. Click this "
    "link immediately."
)

results = []  # (check, expected, actual, passed: bool)


def record(check, expected, actual, passed):
    results.append((check, expected, actual, bool(passed)))


def real_llm_fn(system_prompt: str, user_prompt: str) -> str:
    """Minimal real LLM caller — mirrors app.py's Groq branch of
    _dispatch() without importing streamlit."""
    from groq import Groq

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY not set in .env")
    client = Groq(api_key=api_key)
    resp = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    return resp.choices[0].message.content


def broken_llm_fn(system_prompt: str, user_prompt: str) -> str:
    """Deliberately malformed response to prove the fallback path holds."""
    return "Sorry, I cannot help with that request. <<<not json at all>>>"


print("=" * 70)
print("1) analyze_message on the brief's example, per channel")
print("=" * 70)

per_channel_analyses = {}
for channel in ["email", "sms", "whatsapp"]:
    analysis = engine.analyze_message(BRIEF_EXAMPLE, channel, llm_fn=real_llm_fn)
    per_channel_analyses[channel] = analysis
    flag_phrases = [f["phrase"] for f in analysis.get("flags", [])]

    print(f"\n[{channel.upper()}]")
    print(f"  label:       {analysis.get('label')}")
    print(f"  risk_score:  {analysis.get('risk_score')}")
    print(f"  confidence:  {analysis.get('confidence')}")
    print(f"  flags:       {flag_phrases}")
    print(f"  next_action: {analysis.get('safe_next_action')}")

    record(
        f"analyze_message label for [{channel}]",
        "Suspicious or High Risk (scam example)",
        analysis.get("label"),
        analysis.get("label") in ("Suspicious", "High Risk"),
    )
    record(
        f"analyze_message flags non-empty for [{channel}]",
        "at least 1 flag",
        f"{len(analysis.get('flags', []))} flags",
        len(analysis.get("flags", [])) > 0,
    )

print()
print("=" * 70)
print("2) Every flag['phrase'] resolves to a verbatim span (build_teach_layer)")
print("=" * 70)

all_spans_ok = True
for channel, analysis in per_channel_analyses.items():
    teach = engine.build_teach_layer(analysis, BRIEF_EXAMPLE)
    n_flags = len(analysis.get("flags", []))
    n_highlighted = len(teach["highlighted_flags"])
    channel_ok = n_highlighted == n_flags
    all_spans_ok = all_spans_ok and channel_ok

    for h in teach["highlighted_flags"]:
        substr = BRIEF_EXAMPLE[h["start"] : h["end"]]
        span_ok = substr.lower() == h["phrase"].lower()
        record(
            f"span resolves verbatim [{channel}] '{h['phrase'][:30]}'",
            "text[start:end] == phrase",
            f"'{substr[:30]}'",
            span_ok,
        )

    print(
        f"[{channel}] flags={n_flags} highlighted={n_highlighted} "
        f"teach_tips={teach['teach_tips']}"
    )

record(
    "all flags produced a resolvable span, every channel",
    "highlighted count == flags count",
    "match" if all_spans_ok else "mismatch",
    all_spans_ok,
)

print()
print("=" * 70)
print("3) generate_drill / score_drill shape")
print("=" * 70)

drill = engine.generate_drill(BRIEF_EXAMPLE, "sms", n=3, llm_fn=real_llm_fn)
print(drill)

drill_items = drill.get("drill", [])
drill_shape_ok = (
    isinstance(drill, dict)
    and isinstance(drill_items, list)
    and len(drill_items) >= 1
    and all(
        isinstance(item, dict)
        and isinstance(item.get("message"), str)
        and item["message"].strip() != ""
        and isinstance(item.get("is_scam"), bool)
        and isinstance(item.get("tell"), str)
        for item in drill_items
    )
)
record(
    "generate_drill shape",
    "{'drill': [{'message': str, 'is_scam': bool, 'tell': str}, ...]}",
    f"{len(drill_items)} well-formed items" if drill_shape_ok else "malformed items",
    drill_shape_ok,
)

fake_answers = [item["is_scam"] for item in drill_items]  # answer everything correctly
scored = engine.score_drill(fake_answers, drill)
score_ok = (
    scored["correct_count"] == len(drill_items) and scored["total"] == len(drill_items)
)
record(
    "score_drill counts correct answers",
    f"correct_count == total == {len(drill_items)}",
    f"correct_count={scored['correct_count']}, total={scored['total']}",
    score_ok,
)

print()
print("=" * 70)
print("4) A malformed LLM response triggers the fallback, not a crash")
print("=" * 70)

try:
    broken_analysis = engine.analyze_message(BRIEF_EXAMPLE, "sms", llm_fn=broken_llm_fn)
    analysis_crashed = False
except Exception as e:
    broken_analysis = None
    analysis_crashed = True
    print(f"  CRASHED: {e}")

fallback_ok = (
    not analysis_crashed
    and isinstance(broken_analysis, dict)
    and broken_analysis.get("_fallback") is True
    and broken_analysis.get("label") in engine.VALID_LABELS
    and broken_analysis.get("channel") == "sms"
)
print(f"  analyze_message fallback: {broken_analysis}")
record(
    "analyze_message with malformed LLM output",
    "no crash, dict with _fallback=True",
    "CRASHED" if analysis_crashed else ("_fallback=True" if fallback_ok else "no fallback flag"),
    fallback_ok,
)

try:
    broken_drill = engine.generate_drill(BRIEF_EXAMPLE, "sms", n=3, llm_fn=broken_llm_fn)
    drill_crashed = False
except Exception as e:
    broken_drill = None
    drill_crashed = True
    print(f"  CRASHED: {e}")

drill_fallback_ok = (
    not drill_crashed
    and isinstance(broken_drill, dict)
    and broken_drill.get("_fallback") is True
    and len(broken_drill.get("drill", [])) >= 1
)
print(f"  generate_drill fallback: {broken_drill}")
record(
    "generate_drill with malformed LLM output",
    "no crash, dict with _fallback=True, >=1 items",
    "CRASHED" if drill_crashed else ("fallback ok" if drill_fallback_ok else "no fallback"),
    drill_fallback_ok,
)

print()
print("=" * 70)
print("RESULTS TABLE")
print("=" * 70)
print(f"{'check':<58} | {'expected':<42} | {'actual':<32} | pass?")
print("-" * 145)
all_passed = True
for check, expected, actual, passed in results:
    all_passed = all_passed and passed
    print(
        f"{check:<58} | {str(expected):<42} | {str(actual):<32} | "
        f"{'PASS' if passed else 'FAIL'}"
    )

print()
print("ALL CHECKS PASSED" if all_passed else "SOME CHECKS FAILED")
sys.exit(0 if all_passed else 1)
