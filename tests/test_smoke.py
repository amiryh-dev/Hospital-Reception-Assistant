"""Smoke tests.  Run:  python -m pytest -q tests     (or: python tests/test_smoke.py)

The system itself is online only (Groq API). These tests replace the LLM with a small deterministic FAKE LLM,
so they run without a key or internet and test the wiring, the LangGraph flow and the code checks.
They do NOT test the quality of a real model: for that run `python evaluate.py` with GROQ_API_KEY set."""
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import agents  # noqa: E402
import reflection  # noqa: E402
from agents import DISCLAIMER, Planner, ReceptionAssistant  # noqa: E402
from text_utils import NOT_IN_KB, split_sentences, words  # noqa: E402
from tools import patient_lookup  # noqa: E402


# ------------------------------------------------------------------ fake LLM
def _sources(user):
    m = re.search(r"Sources:\n(\{.*?\n\})", user, re.S)
    import json
    return json.loads(m.group(1)) if m else {}


def _extract(user):
    """Fake writer/rewriter: first sentence of source 1 (+ the DB fact), each with its citation."""
    src = _sources(user)
    parts = []
    if "DB" in src:
        parts.append(src["DB"])
    if "1" in src:
        body = src["1"].split(": ", 1)[-1]
        parts.append(split_sentences(body)[0].rstrip(".") + " [1].")
    return " ".join(parts + [DISCLAIMER])


def _judge(user):
    """Fake judge: a cited sentence is unsupported if < 50% of its words are in its sources; relevance 1."""
    src = _sources(user)
    listing = user.split("Answer sentences:\n", 1)[1].splitlines()
    bad = []
    for line in listing:
        n, _, sent = line.partition(". ")
        refs = re.findall(r"\[(\d+|DB)\]", sent)
        sw = words(re.sub(r"\[(\d+|DB)\]", "", sent))
        src_w = set().union(*(words(src.get(r, "")) for r in refs)) if refs else set()
        if refs and sw and len(sw & src_w) / len(sw) < 0.5:
            bad.append(int(n))
    return {"relevance": 1, "unsupported": bad, "reason": "fake judge"}


class FakeLLM:
    def __init__(self):
        self.calls = []
        self.writer = _extract           # can be replaced per test
        self.reviser = _extract
        self.judge = _judge
        self.plan = {"use_insurance": False, "use_policy": False, "search_query": None}
        self.tool_id = None              # None -> the ID in the question

    def call_llm(self, system, user, model=None, max_tokens=None):
        self.calls.append(system[:30])
        if system.startswith("You revise"):
            return self.reviser(user)
        return self.writer(user)

    def call_json(self, system, user, model=None, max_tokens=None):
        self.calls.append(system[:30])
        if "route questions" in system:
            return dict(self.plan, search_query=self.plan["search_query"] or user)
        if "asked staff for the patient ID" in system:
            return {"needed": "P-" not in user, "reason": "fake clarify judge"}
        return self.judge(user)

    def call_tool(self, system, user, tools, model=None):
        self.calls.append("tool")
        pid = self.tool_id or re.search(r"P-\d{4}", user).group(0)
        return {"name": "patient_lookup_tool", "args": {"patient_id": pid}}


@pytest.fixture(autouse=True)
def fake(monkeypatch):
    f = FakeLLM()
    for mod in (agents, reflection):
        for name in ("call_llm", "call_json", "call_tool"):
            if hasattr(mod, name):
                monkeypatch.setattr(mod, name, getattr(f, name))
    return f


BOT = ReceptionAssistant()


# ------------------------------------------------------------------ tools and data
def test_lookup_returns_minimum_fields_only():
    facts = patient_lookup("P-1017")
    assert facts["found"] and facts["card_status"] == "expired"
    assert not {"first_name", "last_name", "phone", "address", "birth_date"} & set(facts)


def test_unknown_patient():
    assert patient_lookup("P-9999")["found"] is False


def test_rag_workers_are_langchain_tools():
    from tools import get_retriever, insurance_search_tool, patient_lookup_tool, policy_search_tool
    hits = insurance_search_tool.invoke({"query": "OHIP waiting period", "k": 2})
    assert len(hits) == 2 and all(h["doc_type"] == "insurance" for h in hits)
    assert policy_search_tool.invoke({"query": "private room charge"})[0]["doc_type"] == "policy"
    assert patient_lookup_tool.invoke({"patient_id": "P-1017"})["card_status"] == "expired"
    docs = get_retriever("policy", k=1).invoke("caller asks for phone number")
    assert docs[0].metadata["doc_id"] == "privacy_requests"


# ------------------------------------------------------------------ planner / routing
def test_routing_patient_question_uses_both_rag_agents():
    p = Planner().plan("Patient P-1020 needs a clinic visit. Do they pay anything?")
    assert p["patient_id"] == "P-1020" and p["use_insurance"] and p["use_policy"]


def test_llm_plan_is_merged_with_keyword_rules(fake):
    """Online evaluation: the LLM alone missed a needed RAG agent on 7/36 questions, so a worker is called if
    the LLM OR the keyword rules ask for it."""
    fake.plan = {"use_insurance": False, "use_policy": True, "search_query": "x"}
    plan = Planner().plan("Is a semi-private room covered by OHIP?")
    assert plan["use_insurance"] and plan["use_policy"]


def test_planner_never_uses_an_invented_patient_id(fake):
    fake.plan = {"patient_id": "P-1017", "use_insurance": True, "use_policy": False, "search_query": "x"}
    assert Planner().plan("Is there a waiting period for OHIP?")["patient_id"] is None


# ------------------------------------------------------------------ LangGraph flow
def test_langgraph_has_all_agent_nodes_and_reflection_loop():
    g = BOT.graph.get_graph()
    assert {"planner", "patient_lookup", "insurance_rag", "policy_rag", "writer", "reflection", "revise"} <= set(g.nodes)
    edges = {(e.source, e.target) for e in g.edges}
    assert ("revise", "reflection") in edges and ("reflection", "revise") in edges  # retry loop
    assert ("planner", "patient_lookup") in edges and ("planner", "insurance_rag") in edges


def test_answer_is_cited_private_relevant_and_has_disclaimer():
    res = BOT.ask("Is a semi-private room covered by OHIP?")
    rep = res["reflection"]
    assert rep["passed"] and rep["privacy"] == 1.0 and rep["citation_coverage"] == 1.0 and rep["relevance"] == 1
    assert "not a final" in res["answer"]
    assert [a for a, _ in res["trace"]][:1] == ["Planner/Router"]


def test_patient_lookup_llm_tool_call_is_checked(fake):
    facts, how = agents.PatientLookupAgent().run("P-1017", "Check coverage for P-1017")
    assert how == "LLM tool call" and facts["card_status"] == "expired"
    fake.tool_id = "P-1018"  # the LLM chose another ID -> not trusted
    facts, how = agents.PatientLookupAgent().run("P-1017", "Check coverage for P-1017")
    assert how.startswith("tool call with the Planner's ID") and facts["patient_id"] == "P-1017"


def test_unknown_patient_says_not_found_and_register_without_llm_writer(fake):
    res = BOT.ask("Patient P-9999 has an expired health card. What should we do?")
    a = res["answer"].lower()
    assert "no record was found" in a and "register" in a and res["reflection"]["passed"]
    assert not any(w in a for w in ("serviceontario", "invalid", "expired", "uninsured"))
    assert res["facts"] == {"patient_id": "P-9999", "found": False}
    assert not any(c.startswith("You help hospital") for c in fake.calls)  # the LLM writer was not used


# ------------------------------------------------------------------ Reflection (code checks + LLM judge)
PRIVACY_SRC = {"1": "Staff must not give a patient's address, phone number, diagnosis or visit history to family "
                   "members, friends, employers or callers without the patient's consent or legal authority. "
                   "Staff should direct such requests to the Privacy Office."}
Q = "A caller asks for a patient's phone number. Can I share it?"


def test_reflection_blocks_pii_and_recovers():
    bad = "The card number is 1234567890-AB [DB]. Free rooms for all [1]."
    res = BOT.ask("Patient P-1017 has an expired health card. What should we do?", bad_draft=bad)
    assert not res["drafts"][0][1]["passed"] and res["drafts"][0][1]["privacy"] == 0.0
    assert res["reflection"]["passed"] and "1234567890" not in res["answer"]


def test_citation_after_period_belongs_to_previous_sentence():
    """Live-test bug: '... members. [1]' was counted for the NEXT sentence and a correct answer scored 0.44."""
    good = ("Staff must not give a patient's phone number to family members without consent. [1] "
            "Staff should direct such requests to the Privacy Office. [1] " + DISCLAIMER)
    rep = BOT.reflection.evaluate(good, PRIVACY_SRC, Q)
    assert rep["passed"] and rep["citation_coverage"] == 1.0 and rep["faithfulness"] == 1.0
    combined = BOT.reflection.evaluate("Staff should direct such requests to the Privacy Office [1, 2]. "
                                       + DISCLAIMER, {**PRIVACY_SRC, "2": "unrelated text"}, Q)
    assert combined["passed"]


def test_unsupported_claims_are_rejected():
    bad = "The hospital gives a free private room to every patient. [1] Just send them home. [1] " + DISCLAIMER
    rep = BOT.reflection.evaluate(bad, PRIVACY_SRC, Q)
    assert not rep["passed"] and rep["faithfulness"] == 0.0
    uncited = "Staff should direct such requests to the Privacy Office. Just send them home. [1] " + DISCLAIMER
    assert BOT.reflection.evaluate(uncited, PRIVACY_SRC, Q)["citation_coverage"] == 0.5


def test_not_in_kb_answer_is_accepted_without_citation():
    """Live-test bug: an honest 'the sources do not say' answer was rejected for having no citation."""
    rep = BOT.reflection.evaluate(NOT_IN_KB + " " + DISCLAIMER, PRIVACY_SRC, "What are the visiting hours?")
    assert rep["passed"] and rep["citation_coverage"] == 1.0


def test_off_topic_answer_is_rejected_by_the_judge(fake):
    """Live-test bug: a cited answer about room charges 'passed' for a question about visiting hours."""
    fake.judge = lambda user: {"relevance": 0, "unsupported": [], "reason": "talks about room charges"}
    good_but_off_topic = "Staff should direct such requests to the Privacy Office [1]. " + DISCLAIMER
    rep = BOT.reflection.evaluate(good_but_off_topic, PRIVACY_SRC, "What are the visiting hours?")
    assert not rep["passed"] and rep["relevance"] == 0 and any(NOT_IN_KB in f for f in rep["feedback"])


def test_out_of_scope_question_ends_with_not_in_kb(fake):
    """Full graph: the writer goes off-topic, the judge says 'not relevant', the rewrite says 'not in the KB'."""
    fake.judge = lambda user: {"relevance": 1 if "does not contain" in user else 0, "unsupported": [], "reason": "x"}
    fake.reviser = lambda user: NOT_IN_KB + " " + DISCLAIMER
    res = BOT.ask("What are the visiting hours in the cardiology ward?")
    assert not res["drafts"][0][1]["passed"] and res["reflection"]["passed"]
    assert res["answer"].startswith(NOT_IN_KB) and res["revisions"] == 1


# ------------------------------------------------------------------ LLM client (LangChain ChatGroq), online only
def test_langchain_chat_model_wiring(monkeypatch):
    """call_llm / call_tool / call_json go through a LangChain chat model (a fake one here, no network)."""
    from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
    from langchain_core.messages import AIMessage
    import llm

    class Fake(FakeMessagesListChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

    fake = Fake(responses=[AIMessage("hello [1]."),
                           AIMessage("", tool_calls=[{"name": "patient_lookup_tool", "args": {"patient_id": "P-1017"}, "id": "c1"}]),
                           AIMessage('Sure: {"relevance": 1, "unsupported": []}')])
    monkeypatch.setenv("GROQ_API_KEY", "test")
    monkeypatch.setattr(llm, "chat_model", lambda *a, **k: fake)
    assert llm.call_llm("sys", "user") == "hello [1]."
    assert llm.call_tool("sys", "user", []) == {"name": "patient_lookup_tool", "args": {"patient_id": "P-1017"}}
    assert llm.call_json("sys", "user") == {"relevance": 1, "unsupported": []}


def test_no_key_is_a_clear_error(monkeypatch):
    import llm
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(llm.LLMError, match="online only"):
        llm.call_llm("sys", "user")


if __name__ == "__main__":
    sys.exit(pytest.main(["-q", __file__]))


def test_cited_numbers_only_cited_sources():
    from reflection import cited_numbers
    assert cited_numbers("Renew the card [1]. Emergency care first. [3]") == {1, 3}
    assert cited_numbers("Uses [1, 2] here.") == {1, 2}
    assert cited_numbers("The hospital knowledge base does not contain this information; please ask a supervisor.") == set()


def test_vague_question_asks_for_patient_id(fake):
    """'Will they be charged?' has no patient ID and no coverage type: the graph must ask, not guess."""
    from reflection import is_clarify
    fake.plan = dict(fake.plan, needs_clarification=True)
    bot = ReceptionAssistant()
    res = bot.ask("Will they be charged?")
    assert is_clarify(res["answer"]) and "Note:" in res["answer"]
    assert res["reflection"]["passed"] and res["hits"] == []
    assert [a for a, _ in res["trace"]] == ["Planner/Router", "Planner/Router", "Reflection"]


def test_patient_id_overrides_clarification(fake):
    """With a patient ID the question is never 'too vague': the lookup tool gives the missing facts."""
    fake.plan = dict(fake.plan, needs_clarification=True)
    plan = Planner().plan("Patient P-1017: will they be charged?")
    assert plan["patient_id"] == "P-1017" and plan["needs_clarification"] is False


def test_guessing_answer_rejected_by_judge(fake):
    """The judge gives relevance 0 to an answer that assumes the patient is uninsured."""
    fake.judge = lambda user: {"relevance": 0, "unsupported": [], "reason": "assumes the patient is uninsured"}
    src = {"1": "Uninsured patients pay a $500 deposit for a clinic visit."}
    rep = reflection.ReflectionAgent().evaluate(
        "Uninsured patients pay a $500 deposit for a clinic visit [1]. " + DISCLAIMER, src, "Will they be charged?")
    assert not rep["passed"] and rep["relevance"] == 0


def test_clarify_rejected_when_question_has_patient_id(fake):
    """The clarify judge says asking was not needed when the question already has a patient ID."""
    from text_utils import CLARIFY
    rep = reflection.ReflectionAgent().evaluate(f"{CLARIFY} {DISCLAIMER}", {}, "Patient P-1017: will they be charged?")
    assert rep["relevance"] == 0 and not rep["passed"]
