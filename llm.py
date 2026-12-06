"""Small LLM helper (Groq API, free tier).

LLM mode (recommended for the demo): put GROQ_API_KEY in a .env file (see .env.example), export it, or,
on Streamlit Community Cloud, add it under the app's Settings -> Secrets (read through st.secrets).
  - Planner routing + Reflection rewrite use WORKER_MODEL (fast, cheap)
  - Planner answer writing uses PLANNER_MODEL (better reasoning and writing)
Offline mode: without a key (or with HRA_OFFLINE=1) call_llm() returns None and every agent falls back
to its rule-based logic, so the project always runs, also without internet.

Default models are Groq production models. Groq shut down llama-3.3-70b-versatile and llama-3.1-8b-instant
for the free/developer tier on 2026-08-16 and points to openai/gpt-oss-120b and openai/gpt-oss-20b instead
(https://console.groq.com/docs/deprecations). Override with HRA_PLANNER_MODEL / HRA_WORKER_MODEL.
"""
import os

try:  # optional: read .env if python-dotenv is installed
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


def _key_from_streamlit_secrets():
    """On Streamlit Community Cloud the key lives in st.secrets; copy it into the environment."""
    try:
        import streamlit as st
        for name in ("GROQ_API_KEY", "HRA_PLANNER_MODEL", "HRA_WORKER_MODEL"):
            if not os.getenv(name) and name in st.secrets:
                os.environ[name] = str(st.secrets[name])
    except Exception:  # streamlit missing, or no secrets.toml -> nothing to do
        pass


_key_from_streamlit_secrets()

PLANNER_MODEL = os.getenv("HRA_PLANNER_MODEL", "openai/gpt-oss-120b")  # reasoning + writing
WORKER_MODEL = os.getenv("HRA_WORKER_MODEL", "openai/gpt-oss-20b")     # cheap + fast

LAST_ERROR = None  # last API error, shown in the UI when the system had to fall back to rules


def has_key() -> bool:
    return bool(os.getenv("GROQ_API_KEY"))


def llm_available() -> bool:
    return has_key() and os.getenv("HRA_OFFLINE") != "1"


def call_llm(system: str, user: str, model: str = PLANNER_MODEL, max_tokens: int = 600):
    global LAST_ERROR
    if not llm_available():
        return None
    try:
        from groq import Groq
        client = Groq(timeout=30)  # reads GROQ_API_KEY
        extra = {}
        if "gpt-oss" in model:
            # reasoning models: keep thinking short; reasoning tokens also count, so leave room
            extra = {"reasoning_effort": "low"}
            max_tokens += 1024
        resp = client.chat.completions.create(
            model=model, temperature=0, max_tokens=max_tokens,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}], **extra)
        LAST_ERROR = None
        return resp.choices[0].message.content or ""
    except Exception as e:  # network/key/model problems -> fall back to rules
        LAST_ERROR = f"{type(e).__name__}: {e}"
        print(f"[llm] falling back to rules: {LAST_ERROR}")
        return None
