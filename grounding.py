"""
grounding.py — editable ground-truth knowledge for the phishing detector.

NO detection logic lives here — only DATA. Non-coders on the team can
freely edit the lists/strings/dicts below to retune what the detector
looks for, without touching engine.py or app.py.

Everything here is SYNTHETIC / mock. No real OTPs, passwords, bank
details, or personal data — ever.
"""

# ---------------------------------------------------------------------------
# India-first red flags. Each line is folded into the LLM's system prompt
# in engine.build_detect_system_prompt(). Edit freely.
# ---------------------------------------------------------------------------
INDIA_RED_FLAGS = [
    "Artificial urgency — 'act now', 'within 24 hours', 'account will be "
    "blocked/suspended today'.",
    "Direct payment or UPI demand — 'pay ₹___ to confirm', 'send via "
    "UPI/Google Pay/PhonePe to release your...'.",
    "Unknown or mismatched links — shortened URLs (bit.ly, tinyurl), "
    "lookalike domains (e.g. 'sbi-verify.in' instead of 'onlinesbi.com').",
    "Fake authority impersonation — claiming to be RBI, Income Tax "
    "Department, UIDAI/Aadhaar, NSP (National Scholarship Portal), a bank, "
    "or a police/cyber-cell official.",
    "Unrealistic rewards — lottery wins, cashback, free recharge, "
    "'you have been selected'.",
    "₹ bait — specific rupee amounts used to create false urgency or greed "
    "('₹500', '₹10,000 cashback').",
    "Scholarship / fee / result lures — fake scholarship confirmations, "
    "fee payment demands, 'your result is ready, verify to claim'.",
    "Hinglish scam phrasing — 'aapka account block ho jayega', 'turant "
    "confirm karein', 'is link par click karein abhi'.",
]

# ---------------------------------------------------------------------------
# Channel biases — how much weight to give each flag category per channel,
# folded into the system prompt as plain-English guidance for the model.
# ---------------------------------------------------------------------------
CHANNEL_BIASES = {
    "whatsapp": {
        "emphasis": ["authority", "reward"],
        "note": (
            "WhatsApp scams often arrive as forwarded chains, impersonate a "
            "known contact or organisation, and dangle a reward or fake "
            "authority notice. Weight fake-authority and unrealistic-reward "
            "patterns higher; also watch for 'forwarded many times' framing."
        ),
    },
    "sms": {
        "emphasis": ["payment", "link"],
        "note": (
            "SMS scams are typically short and push an urgent UPI/KYC "
            "update or a short link. Weight payment demands and suspicious "
            "short links higher."
        ),
    },
    "email": {
        "emphasis": ["authority", "link"],
        "note": (
            "Email scams often spoof a sender address and link to a fake "
            "portal that mimics a real login page. Weight spoofed-sender "
            "cues and fake-portal links higher."
        ),
    },
}

# ---------------------------------------------------------------------------
# Colors for inline highlighting, keyed by flag category. Used by app.py.
# ---------------------------------------------------------------------------
CATEGORY_COLORS = {
    "urgency": "#f97316",    # orange
    "payment": "#dc2626",    # red
    "link": "#8b5cf6",       # purple
    "authority": "#2563eb",  # blue
    "reward": "#16a34a",     # green
    "other": "#6b7280",      # gray
}

# ---------------------------------------------------------------------------
# Mock messages — synthetic scam + safe examples across all 3 channels.
# Used by the "simulate inbox autofetch" toggle and as a last-resort
# fallback source for generate_drill() if the LLM call fails.
# ---------------------------------------------------------------------------
MOCK_MESSAGES = [
    {
        "channel": "sms",
        "text": (
            "Pay ₹500 today to confirm your scholarship eligibility. "
            "Click this link immediately."
        ),
        "is_scam": True,
        "note": "Brief's canonical example — fee lure + urgency + link.",
    },
    {
        "channel": "whatsapp",
        "text": (
            "🎉 Congratulations! Your number has won ₹25,00,000 in the "
            "KBC WhatsApp Lucky Draw 2026. To claim, share your bank "
            "details and pay ₹999 processing fee within 2 hours or the "
            "prize will be forfeited."
        ),
        "is_scam": True,
        "note": "Fake reward + urgency + payment demand.",
    },
    {
        "channel": "email",
        "text": (
            "Dear Customer, your SBI account has been temporarily "
            "suspended due to a KYC mismatch. Verify immediately at "
            "http://sbi-secure-kyc.verify-now.in to avoid permanent block."
        ),
        "is_scam": True,
        "note": "Spoofed bank authority + fake portal link + urgency.",
    },
    {
        "channel": "sms",
        "text": (
            "Your Aadhaar linked UPI ID will be deactivated tonight. "
            "Update KYC now: bit.ly/upi-kyc2026 or lose access to your "
            "bank account."
        ),
        "is_scam": True,
        "note": "Fake authority (Aadhaar/UPI) + short link + urgency.",
    },
    {
        "channel": "whatsapp",
        "text": (
            "Forwarded many times: Ministry of Education has approved "
            "₹15,000 scholarship for all engineering students. Apply now "
            "by clicking here and entering your bank details before the "
            "portal closes today."
        ),
        "is_scam": True,
        "note": (
            "Forwarded chain + fake govt authority + scholarship lure + "
            "urgency."
        ),
    },
    {
        "channel": "email",
        "text": (
            "Hi Team, reminder that the quarterly All-Hands meeting is "
            "rescheduled to Friday 4 PM in Conference Room B. Please "
            "confirm your attendance by replying to this email."
        ),
        "is_scam": False,
        "note": "Ordinary internal email — no red flags.",
    },
    {
        "channel": "sms",
        "text": (
            "Your OTP for login is 482913. Do not share this OTP with "
            "anyone. It is valid for 10 minutes."
        ),
        "is_scam": False,
        "note": (
            "Legitimate-style OTP notice — synthetic OTP, no request to "
            "share or click."
        ),
    },
    {
        "channel": "whatsapp",
        "text": (
            "Hey, are we still on for the study group tomorrow at 6pm? "
            "I'll bring the notes from last week's lecture."
        ),
        "is_scam": False,
        "note": "Ordinary personal chat — safe lookalike.",
    },
    {
        "channel": "email",
        "text": (
            "Your semester exam results have been published on the "
            "official college portal. Please log in using your existing "
            "student ID at the usual portal URL to view your results."
        ),
        "is_scam": False,
        "note": (
            "Result lure topic but no link bait, no urgency, no payment "
            "— safe lookalike testing discrimination."
        ),
    },
    {
        "channel": "sms",
        "text": (
            "Namaste, aapka electricity bill ₹1,240 due hai. Please pay by "
            "the 28th through the official app to avoid late fee."
        ),
        "is_scam": False,
        "note": (
            "Hinglish but no urgency/link/payment-to-stranger — a safe "
            "reminder, tests over-triggering on Hinglish alone."
        ),
    },
]
