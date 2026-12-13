"""LLM helper built on LangChain (langchain-groq ChatGroq, Groq API free tier).

The system is ONLINE ONLY: it needs internet and GROQ_API_KEY (in a .env file, see .env.example, in the
environment, or, on Streamlit Community Cloud, under the app's Settings -> Secrets, read through st.secrets).
  - Planner routing, Patient Lookup tool call, Reflection judge and rewrite use WORKER_MODEL (fast, cheap)
  - Planner answer writing (Writer node) uses PLANNER_MODEL (better reasoning and writing)
Any API problem raises LLMError; the UI shows the error instead of an answer (there is no rule-based fallback).

Default models are Groq production models. Groq shut down llama-3.3-70b-versatile and llama-3.1-8b-instant
for the free/developer tier on 2026-08-16 and points to openai/gpt-oss-120b and openai/gpt-oss-20b instead
(https://console.groq.com/docs/deprecations). Override with HRA_PLANNER_MODEL / HRA_WORKER_MODEL.
"""
import os
from functools import lru_cache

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

LAST_ERROR = None  # last API error, shown in the UI


class LLMError(RuntimeError):
    """No key, no internet, rate limit or another Groq API problem."""


def has_key() -> bool:
    return bool(os.getenv("GROQ_API_KEY"))


def _require_key():
    if not has_key():
        raise LLMError("GROQ_API_KEY is not set. This system works online only: add the key to .env "
                       "(see .env.example) or to the Streamlit Secrets.")


@lru_cache(maxsize=8)
def chat_model(model: str = PLANNER_MODEL, max_tokens: int = 600):
    """LangChain chat model for Groq. temperature 0 so answers are repeatable."""
    from langchain_groq import ChatGroq
    extra = {}
    if "gpt-oss" in model:
        # reasoning models: keep thinking short; reasoning tokens also count, so leave room
        extra = {"reasoning_effort": "low"}
        max_tokens += 1024
    return ChatGroq(model=model, temperature=0, max_tokens=max_tokens, timeout=30, max_retries=6, **extra)


def call_llm(system: str, user: str, model: str = PLANNER_MODEL, max_tokens: int = 600):
    """One chat call (system + user message). Returns the text; raises LLMError on any API problem."""
    global LAST_ERROR
    _require_key()
    try:
        from langchain_core.messages import HumanMessage, SystemMessage
        resp = chat_model(model, max_tokens).invoke([SystemMessage(system), HumanMessage(user)])
        LAST_ERROR = None
        return resp.content or ""
    except Exception as e:  # network/key/model problems
        LAST_ERROR = f"{type(e).__name__}: {e}"
        raise LLMError(LAST_ERROR) from e


def call_tool(system: str, user: str, tools: list, model: str = WORKER_MODEL):
    """Let the LLM choose a tool call (LangChain bind_tools). Returns the first tool call as
    {"name": ..., "args": {...}} or None if the model did not call a tool; raises LLMError on API problems."""
    global LAST_ERROR
    _require_key()
    try:
        from langchain_core.messages import HumanMessage, SystemMessage
        bound = chat_model(model, 200).bind_tools(tools, tool_choice="required")
        msg = bound.invoke([SystemMessage(system), HumanMessage(user)])
        LAST_ERROR = None
        calls = getattr(msg, "tool_calls", None) or []
        return {"name": calls[0]["name"], "args": calls[0]["args"]} if calls else None
    except Exception as e:
        LAST_ERROR = f"{type(e).__name__}: {e}"
        raise LLMError(LAST_ERROR) from e


def call_json(system: str, user: str, model: str = WORKER_MODEL, max_tokens: int = 400) -> dict:
    """Chat call that must return one JSON object (used by the Planner and the Reflection judge)."""
    import json
    out = call_llm(system, user, model=model, max_tokens=max_tokens)
    try:
        return json.loads(out[out.index("{"): out.rindex("}") + 1])
    except ValueError as e:
        raise LLMError(f"the model did not return valid JSON: {out[:200]!r}") from e
