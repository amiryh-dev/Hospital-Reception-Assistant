"""Smoke tests.  Run:  python -m pytest -q tests     (or: python tests/test_smoke.py)
They run in offline mode, so no API key is needed."""
import os
import sys
from pathlib import Path

os.environ["HRA_OFFLINE"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents import DISCLAIMER, Planner, ReceptionAssistant  # noqa: E402
from tools import patient_lookup  # noqa: E402

BOT = ReceptionAssistant()


def test_lookup_returns_minimum_fields_only():
    facts = patient_lookup("P-1017")
    assert facts["found"] and facts["card_status"] == "expired"
    assert not {"first_name", "last_name", "phone", "address", "birth_date"} & set(facts)


def test_unknown_patient():
    assert patient_lookup("P-9999")["found"] is False


def test_routing_patient_question_uses_both_rag_agents():
    p = Planner().plan("Patient P-1020 needs a clinic visit. Do they pay anything?")
    assert p["patient_id"] == "P-1020" and p["use_insurance"] and p["use_policy"]


def test_answer_is_cited_private_and_has_disclaimer():
    res = BOT.ask("Is a semi-private room covered by OHIP?")
    rep = res["reflection"]
    assert rep["passed"] and rep["privacy"] == 1.0 and rep["citation_coverage"] == 1.0
    assert "not a final" in res["answer"]


def test_reflection_blocks_pii_and_recovers():
    bad = "The card number is 1234567890-AB [DB]. Free rooms for all [1]."
    res = BOT.ask("Patient P-1017 has an expired health card. What should we do?", bad_draft=bad)
    assert not res["drafts"][0][1]["passed"]
    assert res["reflection"]["passed"] and "1234567890" not in res["answer"]


def test_llm_path_with_fake_llm(monkeypatch):
    """Checks the LLM-mode code path (JSON plan parsing, LLM answer, LLM rewrite) with a fake LLM.
    This proves the wiring only; it does not test a real model."""
    import agents
    import reflection

    def fake_llm(system, user, model=None, max_tokens=None):
        if "Reply ONLY with JSON" in system:
            return 'Sure: {"patient_id": "P-1017", "use_insurance": false, "use_policy": true, "search_query": "expired card"}'
        return "Renew the card at ServiceOntario [1]. " + agents.DISCLAIMER

    for mod in (agents, reflection):
        monkeypatch.setattr(mod, "llm_available", lambda: True)
        monkeypatch.setattr(mod, "call_llm", fake_llm)
    res = ReceptionAssistant().ask("Patient P-1017 has an expired health card. What should we do?")
    assert res["plan"]["mode"] == "llm"
    assert res["plan"]["use_insurance"] and res["plan"]["use_policy"]  # patient ID forces both
    assert res["answer"].startswith("Renew the card")


PRIVACY_SRC = {"1": "Staff must not give a patient's address, phone number, diagnosis or visit history to family "
                   "members, friends, employers or callers without the patient's consent or legal authority. "
                   "Staff should direct such requests to the Privacy Office."}


def test_citation_after_period_belongs_to_previous_sentence():
    """Live-test bug: '... members. [1]' was counted for the NEXT sentence and a correct answer scored 0.44."""
    good = ("Staff must not give a patient's phone number to family members without consent. [1] "
            "Staff should direct such requests to the Privacy Office. [1] " + DISCLAIMER)
    rep = BOT.reflection.evaluate(good, PRIVACY_SRC)
    assert rep["passed"] and rep["citation_coverage"] == 1.0 and rep["faithfulness"] == 1.0
    combined = BOT.reflection.evaluate("Staff should direct such requests to the Privacy Office [1, 2]. "
                                       + DISCLAIMER, {**PRIVACY_SRC, "2": "unrelated text"})
    assert combined["passed"]


def test_trailing_citations_do_not_rescue_a_bad_draft():
    bad = "The hospital gives a free private room to every patient. [1] Just send them home. [1] " + DISCLAIMER
    rep = BOT.reflection.evaluate(bad, PRIVACY_SRC)
    assert not rep["passed"] and rep["faithfulness"] == 0.0
    uncited = "Staff should direct such requests to the Privacy Office. Just send them home. [1] " + DISCLAIMER
    assert BOT.reflection.evaluate(uncited, PRIVACY_SRC)["citation_coverage"] == 0.5


def test_unknown_patient_says_not_found_and_register():
    res = BOT.ask("Patient P-9999 has an expired health card. What should we do?")
    a = res["answer"].lower()
    assert "no record was found" in a and "register" in a and res["reflection"]["passed"]
    assert not any(w in a for w in ("serviceontario", "invalid", "expired", "uninsured"))
    assert res["facts"] == {"patient_id": "P-9999", "found": False}  # nothing else is looked up or shown


def test_llm_rewrite_that_keeps_failing_falls_back_to_extractive(monkeypatch):
    """Live-test bug: the faulty-draft demo still failed after 2 LLM rewrites. The last rewrite now falls
    back to the extractive answer when the LLM version still does not pass."""
    import agents
    import reflection

    def fake_llm(system, user, model=None, max_tokens=None):
        if "Reply ONLY with JSON" in system:
            return '{"patient_id": null, "use_insurance": true, "use_policy": true, "search_query": "expired card"}'
        return "Every patient gets a free private room. [1] Ask them to leave. [2] " + agents.DISCLAIMER

    for mod in (agents, reflection):
        monkeypatch.setattr(mod, "llm_available", lambda: True)
        monkeypatch.setattr(mod, "call_llm", fake_llm)
    bad = "The hospital gives a free private room to every patient [1]. Just send them home."
    res = ReceptionAssistant().ask("Patient P-1017 has an expired health card. What should we do?", bad_draft=bad)
    assert not res["drafts"][0][1]["passed"] and res["reflection"]["passed"]
    assert "free private room" not in res["answer"]


def test_unknown_patient_does_not_use_llm_writer(monkeypatch):
    import agents
    calls = []

    def fake_llm(system, user, model=None, max_tokens=None):
        calls.append(system)
        if "Reply ONLY with JSON" in system:
            return '{"patient_id": "P-9999", "use_insurance": true, "use_policy": true, "search_query": "card"}'
        return "The card is invalid; send the patient to ServiceOntario [DB]. " + agents.DISCLAIMER

    monkeypatch.setattr(agents, "llm_available", lambda: True)
    monkeypatch.setattr(agents, "call_llm", fake_llm)
    res = ReceptionAssistant().ask("Check coverage for P-9999")
    assert "ServiceOntario" not in res["answer"] and "No record was found" in res["answer"]
    assert len(calls) == 1  # only the planner was asked


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main(["-q", __file__]))


def test_llm_plan_is_merged_with_keyword_rules(monkeypatch):
    """Online evaluation: the LLM alone missed a needed RAG agent on 7/36 questions. The planner now calls a
    worker if the LLM OR the keyword rules ask for it."""
    import agents

    def fake_llm(system, user, model=None, max_tokens=None):
        return '{"patient_id": null, "use_insurance": false, "use_policy": true, "search_query": "x"}'

    monkeypatch.setattr(agents, "llm_available", lambda: True)
    monkeypatch.setattr(agents, "call_llm", fake_llm)
    plan = agents.Planner().plan("Is a semi-private room covered by OHIP?")
    assert plan["use_insurance"] and plan["use_policy"]
