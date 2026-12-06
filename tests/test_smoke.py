"""Smoke tests.  Run:  python -m pytest -q tests     (or: python tests/test_smoke.py)
They run in offline mode, so no API key is needed."""
import os
import sys
from pathlib import Path

os.environ["HRA_OFFLINE"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents import Planner, ReceptionAssistant  # noqa: E402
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


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main(["-q", __file__]))
