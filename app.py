"""
Hackathon LLM Scaffold — Streamlit + multi-provider LLM.

Run with:  streamlit run app.py

This file is a THIN UI layer. All phishing-detection logic lives in
engine.py (no streamlit imports, unit-testable) and all editable
ground-truth data lives in grounding.py (India-first rules, channel
biases, mock messages) — see verify.py for a standalone check of both.

The LLM plumbing below (PROVIDER_MODELS, ENV_KEYS, sidebar, _dispatch,
call_llm) is unchanged from yesterday's scaffold.
"""

import html
import os

import streamlit as st
from dotenv import load_dotenv

import engine
import grounding

load_dotenv()

# ==============================================================
# ===================  EDIT THIS BLOCK  =======================
# ==============================================================

APP_TITLE = "🛡️ AI Phishing Detector — India Edition"

SYSTEM_PROMPT = """\
You are a helpful assistant competing in a hackathon.
Read the user's inputs (and any attached file context) carefully,
then produce a clear, well-structured, and directly useful answer.
If context from an uploaded file is provided, ground your answer in it.
"""

# ==============================================================
# =================  END EDIT THIS BLOCK  =====================
# ==============================================================


st.set_page_config(page_title=APP_TITLE, layout="wide")

PROVIDER_MODELS = {
    "Groq": ["llama-3.3-70b-versatile", "llama-3.1-8b-instant", "mixtral-8x7b-32768"],
    "Gemini": ["gemini-1.5-flash", "gemini-1.5-pro", "gemini-2.0-flash-exp"],
    "OpenAI": ["gpt-4o-mini", "gpt-4o", "gpt-3.5-turbo"],
}

ENV_KEYS = {
    "Groq": "GROQ_API_KEY",
    "Gemini": "GEMINI_API_KEY",
    "OpenAI": "OPENAI_API_KEY",
}


# ----------------------------------------------------------------
# Sidebar: provider / model / API key
# ----------------------------------------------------------------
with st.sidebar:
    st.header("LLM settings")

    provider = st.selectbox("Provider", list(PROVIDER_MODELS.keys()), index=0, key="provider")
    model = st.selectbox("Model", PROVIDER_MODELS[provider], index=0, key="model")

    env_key_name = ENV_KEYS[provider]
    key_from_env = os.getenv(env_key_name, "")

    if key_from_env:
        st.success(f"{env_key_name} found in environment.")
        api_key_input = ""
    else:
        api_key_input = st.text_input(
            f"{env_key_name} (not found in environment)",
            type="password",
            key="api_key_input",
        )

    st.session_state["api_key"] = key_from_env or api_key_input


# ----------------------------------------------------------------
# LLM call — multi-provider, lazy-imported, single entry point
# ----------------------------------------------------------------
def _dispatch(messages: list) -> str:
    """messages: list of {"role": "system"/"user"/"assistant", "content": str}"""
    provider = st.session_state.get("provider", "Groq")
    model = st.session_state.get("model")
    api_key = st.session_state.get("api_key")

    if not api_key:
        raise RuntimeError(
            f"No API key for {provider}. Set {ENV_KEYS[provider]} in your .env "
            f"or paste it in the sidebar."
        )

    if provider == "Groq":
        try:
            from groq import Groq
        except ImportError:
            raise RuntimeError("The 'groq' package isn't installed. Run: pip install groq")
        client = Groq(api_key=api_key)
        resp = client.chat.completions.create(model=model, messages=messages)
        return resp.choices[0].message.content

    elif provider == "Gemini":
        try:
            import google.generativeai as genai
        except ImportError:
            raise RuntimeError(
                "The 'google-generativeai' package isn't installed. "
                "Run: pip install google-generativeai"
            )
        genai.configure(api_key=api_key)
        system_msgs = [m["content"] for m in messages if m["role"] == "system"]
        convo_msgs = [m for m in messages if m["role"] != "system"]
        gmodel = genai.GenerativeModel(
            model, system_instruction="\n".join(system_msgs) or None
        )
        # Gemini wants a single history of alternating user/model turns; for
        # simplicity we flatten everything into one prompt string.
        flat = "\n\n".join(f"{m['role'].upper()}: {m['content']}" for m in convo_msgs)
        resp = gmodel.generate_content(flat)
        return resp.text

    elif provider == "OpenAI":
        try:
            from openai import OpenAI
        except ImportError:
            raise RuntimeError("The 'openai' package isn't installed. Run: pip install openai")
        client = OpenAI(api_key=api_key)
        resp = client.chat.completions.create(model=model, messages=messages)
        return resp.choices[0].message.content

    else:
        raise RuntimeError(f"Unknown provider: {provider}")


def call_llm(prompt: str) -> str:
    """Single-turn call using SYSTEM_PROMPT. Kept from the original scaffold."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    return _dispatch(messages)


def llm_json(system_prompt: str, user_prompt: str) -> str:
    """Adapter injected into engine.py: each phishing-detector organ needs
    its OWN system prompt (unlike call_llm's fixed SYSTEM_PROMPT above), so
    this reuses _dispatch() directly without touching it."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    return _dispatch(messages)


engine.set_llm_fn(llm_json)


# ==================================================================
# Session state defaults (session-only, no DB)
# ==================================================================
_DEFAULTS = {
    "immunity_score": 0,
    "last_analysis": None,
    "last_teach": None,
    "last_text": "",
    "last_channel": "sms",
    "drill": None,
    "drill_index": 0,
    "drill_answers": [],
}
for _key, _default in _DEFAULTS.items():
    if _key not in st.session_state:
        st.session_state[_key] = _default


# ==================================================================
# Rendering helpers (pure string/HTML building — no detection logic)
# ==================================================================
LABEL_COLORS = {"Safe": "#16a34a", "Suspicious": "#d97706", "High Risk": "#dc2626"}


def render_verdict_badge(label: str, risk_score: int, confidence: int) -> str:
    color = LABEL_COLORS.get(label, "#6b7280")
    return (
        f'<div style="display:inline-block;padding:6px 14px;border-radius:999px;'
        f'background:{color}22;border:1px solid {color};color:{color};'
        f'font-weight:600;font-size:0.95rem;">{html.escape(label)} &middot; '
        f'risk {risk_score}/100 &middot; confidence {confidence}/100</div>'
    )


def render_highlighted_message(text: str, highlighted_flags: list) -> str:
    """Builds an HTML string with colored <mark> spans. All raw text is
    HTML-escaped before insertion, so this is safe against markup
    injection even though the source text is user-pasted."""
    if not highlighted_flags:
        return f"<div>{html.escape(text)}</div>"

    pieces = []
    cursor = 0
    for flag in sorted(highlighted_flags, key=lambda f: f["start"]):
        start, end = flag["start"], flag["end"]
        if start < cursor:
            continue  # overlapping flag — skip rather than risk broken HTML
        pieces.append(html.escape(text[cursor:start]))
        color = grounding.CATEGORY_COLORS.get(flag["category"], grounding.CATEGORY_COLORS["other"])
        title_attr = html.escape(flag.get("why", ""), quote=True)
        safe_phrase = html.escape(text[start:end])
        pieces.append(
            f'<mark style="background:{color}33;border-bottom:2px solid {color};'
            f'padding:0 2px;border-radius:3px;" title="{title_attr}">{safe_phrase}</mark>'
        )
        cursor = end
    pieces.append(html.escape(text[cursor:]))
    return f"<div>{''.join(pieces)}</div>"


# ==================================================================
# UI
# ==================================================================
st.title(APP_TITLE)
st.caption(
    "All messages here are synthetic/mock examples. This tool ADVISES — "
    "you always decide what to do next. It never acts on your behalf."
)

with st.expander("📥 Simulate inbox autofetch (load a mock message)"):
    autofetch_on = st.checkbox(
        "Load a pre-written mock message instead of typing my own",
        key="autofetch_toggle",
    )
    picked_mock = None
    if autofetch_on:
        mock_labels = [
            f"[{m['channel'].upper()}] {'🚩 scam' if m['is_scam'] else '✅ safe'} — {m['text'][:55]}..."
            for m in grounding.MOCK_MESSAGES
        ]
        mock_idx = st.selectbox(
            "Choose a mock message",
            range(len(mock_labels)),
            format_func=lambda i: mock_labels[i],
        )
        picked_mock = grounding.MOCK_MESSAGES[mock_idx]

CHANNEL_DISPLAY = ["Email", "SMS", "WhatsApp"]
CHANNEL_KEYS = ["email", "sms", "whatsapp"]

with st.form("scan_form"):
    default_channel = picked_mock["channel"] if picked_mock else st.session_state["last_channel"]
    channel_display = st.selectbox(
        "Channel", CHANNEL_DISPLAY, index=CHANNEL_KEYS.index(default_channel)
    )
    default_text = picked_mock["text"] if picked_mock else st.session_state["last_text"]
    message_text = st.text_area(
        "Message",
        value=default_text,
        height=140,
        placeholder="Paste the suspicious message here...",
    )
    scan_clicked = st.form_submit_button("🔍 Scan message", type="primary")

if scan_clicked:
    channel = channel_display.lower()
    st.session_state["last_channel"] = channel
    st.session_state["last_text"] = message_text

    if not message_text.strip():
        st.warning("Paste a message first.")
    else:
        with st.spinner("Scanning..."):
            try:
                analysis = engine.analyze_message(message_text, channel)
            except Exception as e:
                st.error(f"Detection failed unexpectedly: {e}")
                analysis = None

        if analysis is not None:
            st.session_state["last_analysis"] = analysis
            st.session_state["last_teach"] = engine.build_teach_layer(analysis, message_text)
            st.session_state["drill"] = None
            st.session_state["drill_index"] = 0
            st.session_state["drill_answers"] = []

analysis = st.session_state.get("last_analysis")
teach = st.session_state.get("last_teach")

if analysis:
    st.divider()
    st.markdown(
        render_verdict_badge(analysis["label"], analysis["risk_score"], analysis["confidence"]),
        unsafe_allow_html=True,
    )

    if analysis.get("_fallback"):
        st.info(
            "Automated analysis couldn't complete, so a safe fallback verdict "
            "is shown. Treat this message with caution regardless."
        )

    st.markdown("**Message with flagged phrases highlighted:**")
    st.markdown(
        render_highlighted_message(st.session_state["last_text"], teach["highlighted_flags"]),
        unsafe_allow_html=True,
    )

    if teach["highlighted_flags"]:
        st.markdown("**Flags found:**")
        for f in teach["highlighted_flags"]:
            color = grounding.CATEGORY_COLORS.get(f["category"], grounding.CATEGORY_COLORS["other"])
            st.markdown(
                f"- <span style='color:{color};font-weight:600;'>"
                f"[{f['category'].upper()} · {f['severity']}]</span> "
                f"&ldquo;{html.escape(f['phrase'])}&rdquo; — {html.escape(f['why'])}",
                unsafe_allow_html=True,
            )

    st.markdown("**What to learn from this:**")
    for tip in teach["teach_tips"]:
        st.markdown(f"- {tip}")

    st.success(f"✅ Safe next action: {analysis['safe_next_action']}")

    st.divider()
    if st.button("💉 Vaccinate me — drill me on this scam pattern"):
        with st.spinner("Building your drill..."):
            try:
                drill = engine.generate_drill(
                    st.session_state["last_text"], analysis["channel"], n=3
                )
            except Exception as e:
                st.error(f"Couldn't build a drill: {e}")
                drill = None

        if drill is not None:
            st.session_state["drill"] = drill
            st.session_state["drill_index"] = 0
            st.session_state["drill_answers"] = []

drill = st.session_state.get("drill")
if drill:
    st.divider()
    st.subheader("💉 Immunity Drill")
    items = drill.get("drill", [])
    idx = st.session_state["drill_index"]

    if idx < len(items):
        item = items[idx]
        st.markdown(f"**Item {idx + 1} of {len(items)}**")
        st.markdown(render_highlighted_message(item["message"], []), unsafe_allow_html=True)

        col1, col2 = st.columns(2)
        with col1:
            scam_clicked = st.button("🚩 This is a scam", key=f"drill_scam_{idx}")
        with col2:
            safe_clicked = st.button("✅ This is safe", key=f"drill_safe_{idx}")

        if scam_clicked or safe_clicked:
            user_answer = bool(scam_clicked)
            st.session_state["drill_answers"].append(user_answer)
            is_correct = user_answer == item["is_scam"]
            if is_correct:
                st.success(f"Correct! {item['tell']}")
            else:
                st.error(f"Not quite. {item['tell']}")
            st.session_state["drill_index"] += 1
            st.rerun()
    else:
        result = engine.score_drill(st.session_state["drill_answers"], drill)
        gained = result["correct_count"] * 10
        st.session_state["immunity_score"] = min(100, st.session_state["immunity_score"] + gained)

        st.markdown(f"### Drill complete: {result['correct_count']}/{result['total']} correct")
        for fb in result["feedback"]:
            icon = "✅" if fb["is_correct"] else "❌"
            st.markdown(f"{icon} *{fb['message']}* — {fb['tell']}")

        # Clear so the next "Vaccinate me" click builds a fresh drill; the
        # immunity score itself persists in session_state.
        st.session_state["drill"] = None

st.sidebar.divider()
st.sidebar.metric("💉 Immunity score", f"{st.session_state.get('immunity_score', 0)}/100")
