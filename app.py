"""Streamlit UI.   streamlit run app.py"""
import os

import streamlit as st

import llm
from agents import ReceptionAssistant
from cli import SAMPLES
from db import log_result
from tools import _get_collection, ensure_patient_db

st.set_page_config(page_title="Hospital Reception Assistant", page_icon="🏥", layout="wide")


@st.cache_resource
def get_bot():
    # On a fresh server (Streamlit Community Cloud) build the data on first start if it is missing.
    ensure_patient_db()
    _get_collection()  # rebuilds ChromaDB from docs/ with ingest.py if needed
    return ReceptionAssistant()


with st.sidebar:
    st.header("Mode")
    has_key = llm.has_key()  # GROQ_API_KEY from .env, the environment or Streamlit secrets
    force_offline = st.toggle("Force offline mode (rules only)", value=not has_key, disabled=not has_key,
                              help="Without GROQ_API_KEY the app always runs offline.")
    os.environ["HRA_OFFLINE"] = "1" if force_offline else "0"
    if llm.llm_available():
        st.success(f"LLM mode: Planner {llm.PLANNER_MODEL}, workers {llm.WORKER_MODEL}")
    else:
        st.info("Offline mode: keyword routing + extractive answers (add GROQ_API_KEY in .env or Streamlit secrets for LLM mode)")
    st.divider()
    st.header("Try a sample question")
    sample = st.radio("Samples", SAMPLES, label_visibility="collapsed")
    st.divider()
    inject = st.checkbox("Demo: inject a faulty draft (shows the Reflection loop)")

st.title("🏥 Hospital Reception Assistant")
st.caption("COMP 248 prototype · 5 agents (Planner → Patient Lookup, Insurance RAG, Policy RAG, Reflection) · "
           "synthetic patients only · " + ("LLM mode (Groq API)" if llm.llm_available() else "offline rule-based mode"))

question = st.text_input("Question from the reception desk", value=sample)
with st.spinner("Loading the knowledge base (first start can take a minute)..."):
    bot = get_bot()
if st.button("Ask", type="primary") or question:
    bad = None
    if inject:
        bad = "The hospital gives a free private room to every patient [1]. Just send them home."
    res = bot.ask(question, bad_draft=bad)
    log_result(res)
    if llm.LAST_ERROR:
        st.warning("The LLM call failed, so this answer used the offline rules: " + llm.LAST_ERROR)
    left, right = st.columns([3, 2])
    with left:
        st.subheader("Answer")
        if res["reflection"]["passed"]:
            st.success(res["answer"])
        else:
            st.warning(res["answer"])
        if res["revisions"]:
            st.subheader("Rejected drafts (Reflection loop)")
            for draft, rep in res["drafts"][:-1]:
                st.error(f"{draft}\n\nScore {rep['score']}, privacy {rep['privacy']}: {' '.join(rep['feedback'])}")
        st.subheader("Sources")
        if res["facts"]:
            st.markdown(f"**[DB]** Synthetic patient database (minimum fields only): `{res['facts']}`")
        for i, h in enumerate(res["hits"], 1):
            with st.expander(f"[{i}] {h['title']} › {h['section']}  (similarity {h['score']})"):
                st.write(h["body"])
                st.caption(h["source"])
    with right:
        r = res["reflection"]
        st.subheader("Reflection check")
        c1, c2, c3 = st.columns(3)
        c1.metric("Score", r["score"])
        c2.metric("Citations", r["citation_coverage"])
        c3.metric("Faithfulness", r["faithfulness"])
        c1.metric("Privacy", "OK" if r["privacy"] == 1 else "LEAK")
        c2.metric("Disclaimer", "Yes" if r["disclaimer"] else "No")
        c3.metric("Revisions", res["revisions"])
        st.subheader("Agent trace")
        for agent, msg in res["trace"]:
            st.markdown(f"**{agent}** — {msg}")
