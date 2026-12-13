"""Streamlit UI (front-desk console + agent view).   streamlit run app.py"""
import html
import re

import streamlit as st

import llm
from agents import ReceptionAssistant
from db import log_result
from reflection import cited_numbers, is_clarify, normalize_citations
from tools import _get_collection, ensure_patient_db

st.set_page_config(page_title="Hospital Reception Assistant", page_icon="🏥", layout="wide")

# Quick questions shown as chips: (label, question). The last two show the honest non-answers.
QUICK = [
    ("Expired card", "Patient P-1017 has an expired health card. What should we do and will they be charged?"),
    ("MRI deposit", "Patient P-1010 wants an MRI. What deposit do we take?"),
    ("Private room", "A patient wants a private room. Is it covered by OHIP and what is the charge?"),
    ("OHIP waiting period", "Is there a waiting period for OHIP for a new permanent resident?"),
    ("Records request", "The daughter of patient P-1003 is asking for her mother's home address and phone number. Can I give it?"),
    ("Visiting hours (not in KB)", "What are the visiting hours in the cardiology ward?"),
    ("\"Will they be charged?\"", "Will they be charged?"),
]
BAD_DRAFT = "The hospital gives a free private room to every patient [1]. Just send them home."

CSS = """
<style>
.block-container {padding-top: 3.2rem;}
div[data-testid="stColumn"] .stButton button {padding:2px 10px;min-height:32px;font-size:13px;border-radius:16px;background:#eef2f7;border:1px solid #e4e7eb;color:#1f2933}
div[data-testid="stColumn"] .stButton button[kind="primary"] {background:#0b3c5d;color:#fff;border-radius:8px;min-height:40px}
.hra-top {background:#0b3c5d;color:#fff;padding:14px 22px;border-radius:10px;display:flex;align-items:center;gap:14px;margin-bottom:14px}
.hra-top h1 {font-size:22px;margin:0;color:#fff;padding:0}
.hra-top .sub {opacity:.8;font-size:13px}
.hra-pill {margin-left:auto;padding:4px 10px;border-radius:12px;font-size:12px;font-weight:600}
.hra-on {background:#1f8a5b;color:#fff} .hra-off {background:#b42318;color:#fff}
.hra-card {background:#fff;border:1px solid #e4e7eb;border-radius:10px;padding:14px 16px;margin-bottom:12px;color:#1f2933}
.hra-h {font-size:12px;color:#52606d;text-transform:uppercase;letter-spacing:.05em;font-weight:600;margin-bottom:8px}
.hra-pt {display:grid;grid-template-columns:1fr 1fr;gap:4px 8px;font-size:13px}
.hra-pt b {color:#334e68}
.hra-badge {display:inline-block;padding:1px 8px;border-radius:10px;font-size:12px;font-weight:600}
.b-red {background:#fde2e1;color:#b42318} .b-green {background:#dcfce7;color:#166534} .b-amber {background:#fef3c7;color:#92400e}
.hra-note {color:#7b8794;font-size:12px;margin-top:6px}
.hra-nodes {display:flex;align-items:center;gap:6px;flex-wrap:wrap}
.hra-n {padding:6px 10px;border-radius:8px;font-size:12px;text-align:center;border:1px solid #cbd2d9;min-width:96px;background:#fff;color:#1f2933}
.hra-n small {display:block;color:#7b8794;font-size:10px;margin-top:1px}
.n-on {background:#e8f5ee;border-color:#2f9e6a} .n-off {opacity:.45;border-style:dashed}
.n-loop {background:#f3e8ff;border-color:#9333ea} .n-warn {background:#fff3cd;border-color:#d39e00}
.hra-arr {color:#9aa5b1}
.hra-ans {font-size:15px;line-height:1.6;color:#1f2933}
.hra-cite {background:#e0e7ff;color:#3730a3;border-radius:4px;padding:0 5px;font-size:12px;font-weight:600}
.hra-pass {border-radius:8px;padding:8px 12px;font-size:13px;font-weight:600;margin-bottom:10px}
.hra-m {display:grid;grid-template-columns:1fr 1fr;gap:8px}
.hra-g {background:#f8fafc;border-radius:8px;padding:8px 10px;color:#1f2933}
.hra-g span {font-size:11px;color:#52606d} .hra-g b {font-size:19px;display:block}
.hra-bar {height:5px;background:#e4e7eb;border-radius:3px;margin-top:4px}
.hra-bar i {display:block;height:5px;border-radius:3px}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


@st.cache_resource
def get_bot():
    # On a fresh server (Streamlit Community Cloud) build the data on first start if it is missing.
    ensure_patient_db()
    _get_collection()  # rebuilds ChromaDB from docs/ with ingest.py if needed
    return ReceptionAssistant()


def card(title, body):
    return f'<div class="hra-card"><div class="hra-h">{title}</div>{body}</div>'


def patient_card(facts):
    if not facts:
        return card("Patient (from SQL tool)", '<div class="hra-note">No patient ID in the question.</div>')
    if not facts.get("found"):
        return card("Patient (from SQL tool)", f'<div style="font-size:18px;font-weight:700">{html.escape(facts["patient_id"])}</div>'
                    '<span class="hra-badge b-red">No record found</span><div class="hra-note">Check the ID or register a new patient.</div>')
    status = facts.get("card_status") or "-"
    color = {"valid": "b-green", "expired": "b-red"}.get(status, "b-amber")
    rows = [("Coverage", facts.get("coverage_type")), ("Card", f'<span class="hra-badge {color}">{html.escape(status.title())}</span>'),
            ("Expiry", facts.get("card_expiry")), ("Insurer", facts.get("insurer")), ("Last visit", facts.get("last_visit"))]
    grid = "".join(f"<b>{k}</b><span>{v if k == 'Card' else html.escape(str(v or '-'))}</span>" for k, v in rows)
    return card("Patient (from SQL tool)", f'<div style="font-size:18px;font-weight:700;margin-bottom:6px">{html.escape(facts["patient_id"])}</div>'
                f'<div class="hra-pt">{grid}</div><div class="hra-note">Minimum fields only. No name, phone or address.</div>')


def node_strip(res):
    """Which LangGraph nodes ran, from the trace."""
    msgs = [(a, m) for a, m in res["trace"]]
    ran = lambda agent, start="": [m for a, m in msgs if a == agent and m.startswith(start)]
    clarify = any("too vague" in m for _, m in msgs)
    ins, pol = ran("Insurance RAG"), ran("Policy RAG")
    attempts = len(ran("Reflection", "attempt"))
    passed = res["reflection"]["passed"]
    look = res.get("facts")
    nodes = [
        ("Planner", "LLM plan", "n-on"),
        ("Patient Lookup", ("SQL tool · LLM call" if look and look.get("found") else "ID not found") if look else "no patient ID", "n-on" if look else "n-off"),
        ("Insurance RAG", f"{len(re.findall(r'#', ins[0]))} chunks" if ins else "not needed", "n-on" if ins else "n-off"),
        ("Policy RAG", f"{len(re.findall(r'#', pol[0]))} chunks" if pol else "not needed", "n-on" if pol else "n-off"),
        ("Writer", llm.PLANNER_MODEL.split("/")[-1] if not clarify else "skipped", "n-off" if clarify else "n-on"),
        ("Clarify", "asked for ID / coverage" if clarify else "not needed", "n-warn" if clarify else "n-off"),
        ("Reflection", f"attempt {attempts} · {'pass' if passed else 'not passed'}", "n-loop"),
        ("Revise", f"{res['revisions']} rewrite(s)" if res["revisions"] else "not needed", "n-loop" if res["revisions"] else "n-off"),
    ]
    parts = []
    for i, (name, sub, cls) in enumerate(nodes):
        if i:
            parts.append('<span class="hra-arr">‖</span>' if name == "Policy RAG" and ins and pol else '<span class="hra-arr">→</span>')
        parts.append(f'<div class="hra-n {cls}">{name}<small>{html.escape(sub)}</small></div>')
    return card("What ran (LangGraph nodes)", f'<div class="hra-nodes">{"".join(parts)}</div>')


def answer_html(answer):
    safe = html.escape(normalize_citations(answer))
    safe = re.sub(r"\[(\d+|DB)\]", r'<span class="hra-cite">\1</span>', safe)
    note = ""
    if "Note:" in safe:
        safe, note = safe.split("Note:", 1)
        note = f'<div class="hra-note">Note:{note}</div>'
    return f'<div class="hra-ans">{safe}</div>{note}'


def gauge(label, value, shown=None, good=True):
    pct = int(max(0.0, min(1.0, float(value))) * 100)
    color = "#2f9e6a" if good else "#d64545"
    return (f'<div class="hra-g"><span>{label}</span><b>{shown if shown is not None else value}</b>'
            f'<div class="hra-bar"><i style="width:{pct}%;background:{color}"></i></div></div>')


def reflection_panel(res):
    r = res["reflection"]
    attempts = res["revisions"] + 1
    if r["passed"]:
        head = f'<div class="hra-pass b-green">✓ Passed on attempt {attempts} · score {r["score"]} (needs 0.8)</div>'
    else:
        head = f'<div class="hra-pass b-amber">⚠ Not passed after {attempts} attempts · score {r["score"]}: check with a supervisor</div>'
    g = "".join([
        gauge("Relevance · LLM judge", r["relevance"], good=r["relevance"] >= 0.5),
        gauge("Faithfulness · LLM judge", r["faithfulness"], good=r["faithfulness"] >= 0.8),
        gauge("Citations · code", r["citation_coverage"], good=r["citation_coverage"] >= 0.8),
        gauge("Privacy · code", r["privacy"], "OK" if r["privacy"] == 1 else "LEAK", good=r["privacy"] == 1),
        gauge("Disclaimer · code", r["disclaimer"], "Yes" if r["disclaimer"] else "No", good=bool(r["disclaimer"])),
        gauge("Rewrites", res["revisions"] / 2, f'{res["revisions"]} / 2', good=True),
    ])
    reason = f'<div class="hra-note">Judge: {html.escape(r["judge_reason"])}</div>' if r.get("judge_reason") else ""
    return card("Reflection check", head + f'<div class="hra-m">{g}</div>' + reason)


# ------------------------------------------------------------------ page
key_ok = llm.has_key()  # GROQ_API_KEY from .env, the environment or Streamlit secrets
pill = '<span class="hra-pill hra-on">● Online · Groq</span>' if key_ok else '<span class="hra-pill hra-off">● No API key</span>'
st.markdown(f'<div class="hra-top"><span style="font-size:24px">🏥</span><h1>Hospital Reception Assistant</h1>'
            f'<span class="sub">Front-desk console · 5 agents on LangGraph · synthetic patients only</span>{pill}</div>',
            unsafe_allow_html=True)

if "q" not in st.session_state:
    st.session_state.q = QUICK[0][1]
    st.session_state.run = False


def pick(question):
    st.session_state.q = question
    st.session_state.run = True


side, main = st.columns([1, 3.4], gap="medium")
with side:
    patient_slot = st.empty()
    prev = st.session_state.get("res")
    patient_slot.markdown(patient_card(prev.get("facts") if prev else None), unsafe_allow_html=True)
    st.markdown('<div class="hra-h">Quick questions</div>', unsafe_allow_html=True)
    for label, q in QUICK:
        st.button(label, key=f"quick_{label}", on_click=pick, args=(q,), use_container_width=True)
    st.markdown('<div class="hra-h" style="margin-top:12px">Demo</div>', unsafe_allow_html=True)
    inject = st.checkbox("Inject a faulty draft (Reflection loop)")
    st.caption(f"Models: {llm.PLANNER_MODEL} (plan/write) · {llm.WORKER_MODEL} (tools, judge, rewrite)")

with main:
    if not key_ok:
        st.error("GROQ_API_KEY is missing. This app works online only: add the key to .env or to the Streamlit Secrets and restart.")
        st.stop()
    c_in, c_btn = st.columns([6, 1])
    question = c_in.text_input("Question from the reception desk", key="q", label_visibility="collapsed",
                               placeholder="Ask a question from the desk…")
    asked = c_btn.button("Ask", type="primary", use_container_width=True)
    with st.spinner("Loading the knowledge base (first start can take a minute)..."):
        bot = get_bot()
    if (asked or st.session_state.run) and question.strip():
        st.session_state.run = False
        with st.spinner("Agents are working (Groq API)..."):
            try:
                res = bot.ask(question, bad_draft=BAD_DRAFT if inject else None)
            except llm.LLMError as e:
                st.error(f"The Groq API call failed, so no answer can be given (the system works online only): {e}")
                st.stop()
        log_result(res)
        st.session_state.res = res
    res = st.session_state.get("res")
    if res:
        patient_slot.markdown(patient_card(res.get("facts")), unsafe_allow_html=True)
        st.markdown(node_strip(res), unsafe_allow_html=True)
        with st.expander("Full trace (step-by-step log)"):
            for agent, msg in res["trace"]:
                st.markdown(f"**{agent}** — {msg}")
        left, right = st.columns([3, 2], gap="medium")
        with left:
            st.markdown(card("Answer", answer_html(res["answer"])), unsafe_allow_html=True)
            used = cited_numbers(res["answer"])
            shown = [(i, h) for i, h in enumerate(res["hits"], 1) if i in used]
            rejected = res["drafts"][:-1]
            t1, t2 = st.tabs([f"Sources ({len(shown) + (1 if res['facts'] else 0)})", f"Rejected drafts ({len(rejected)})"])
            with t1:
                if res["facts"]:
                    f = res["facts"]
                    if f.get("found"):
                        card_txt = f"card {f.get('card_status')}" + (f" (expiry {f['card_expiry']})" if f.get("card_expiry") else "")
                        desc = " · ".join([f["patient_id"], str(f.get("coverage_type")), card_txt, f"insurer {f.get('insurer') or '-'}",
                                           f"last visit {f.get('last_visit') or '-'}"])
                    else:
                        desc = f"{f['patient_id']} · no record found"
                    st.markdown(f"**[DB]** Synthetic patient database (minimum fields only): {desc}")
                for i, h in shown:
                    with st.expander(f"[{i}] {h['title']} › {h['section']}  ·  similarity {h['score']}"):
                        st.write(h["body"])
                        st.caption(h["source"])
                if not shown and not res["facts"]:
                    if is_clarify(res["answer"]):
                        st.info("No search was run: the question needs a patient ID or coverage type first.")
                    else:
                        st.info("No document in the knowledge base answers this question.")
            with t2:
                if not rejected:
                    st.caption("No draft was rejected: the first draft passed the Reflection check.")
                for n, (draft, rep) in enumerate(rejected, 1):
                    st.error(f"**Draft {n}** (score {rep['score']}, relevance {rep['relevance']}, privacy {rep['privacy']})\n\n{draft}\n\n"
                             f"Feedback: {' '.join(rep['feedback'])}")
        with right:
            st.markdown(reflection_panel(res), unsafe_allow_html=True)
