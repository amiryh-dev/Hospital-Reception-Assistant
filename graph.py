"""LangGraph orchestration of the 5 agents (two levels: Planner -> workers, then Writer + Reflection loop).

    START -> planner --(conditional routing)--> patient_lookup | insurance_rag | policy_rag | clarify
             clarify (vague question: no patient ID, no coverage type) -> reflection
             patient_lookup --(conditional: found? which RAG?)--> insurance_rag | policy_rag
             insurance_rag, policy_rag (run in parallel when both are needed) -> writer
             writer -> reflection --(passed or 2 revisions done?)--> END | revise
             revise -> reflection                                   (the reflection retry loop)

Every node is one agent step. The shared state (GraphState) carries the plan, the tool results, the
draft answer, the Reflection reports and a trace that the Streamlit UI shows.
Online only: every agent step that needs an LLM calls Groq through LangChain; an API error stops the run (LLMError).
Draw the graph:  python graph.py   (writes docs/diagrams/langgraph_flow.mmd, a Mermaid diagram)
"""
import json
import operator
from typing import Annotated, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from text_utils import split_sentences


class GraphState(TypedDict, total=False):
    question: str
    bad_draft: Optional[str]                 # demo only: replaces the first draft to show the loop
    plan: dict                               # Planner output (patient_id, use_insurance, use_policy, ...)
    facts: Optional[dict]                    # Patient Lookup tool result
    retrieved: Annotated[list, operator.add]  # chunks from the RAG workers (parallel branches add here)
    hits: list                               # retrieved chunks ranked by score (numbered sources)
    answer: str
    sources: dict                            # {"1": chunk text, ..., "DB": patient fact sentence}
    reports: Annotated[list, operator.add]   # one Reflection report per draft
    drafts: Annotated[list, operator.add]    # (draft, report) pairs
    trace: Annotated[list, operator.add]     # (agent, message) pairs for the UI


def _fmt(hits):
    return ", ".join(f"{x['chunk_id']} ({x['score']})" for x in hits)


def build_graph(bot):
    """bot = ReceptionAssistant (holds planner, lookup, insurance, policy, reflection). Returns the compiled graph."""
    max_rev = bot.MAX_REVISIONS

    # ------------------------------------------------------------------ nodes (one per agent step)
    def planner(state):
        plan = bot.planner.plan(state["question"])
        msg = f"plan ({plan['mode']}): " + json.dumps({k: plan[k] for k in ("patient_id", "use_insurance", "use_policy", "needs_clarification")})
        return {"plan": plan, "facts": None, "trace": [("Planner/Router", msg)]}

    def patient_lookup(state):
        facts, how = bot.lookup.run(state["plan"]["patient_id"], state["question"])
        out = {"facts": facts, "trace": [("Patient Lookup", f"SQL tool ({how}) -> {facts}")]}
        if not facts["found"]:
            # Unknown ID: coverage rules do not apply to someone we have no record of. Only fetch the
            # registration procedure, so staff can check the ID or register a new patient.
            out["plan"] = {**state["plan"], "use_insurance": False, "use_policy": True}
        return out

    def insurance_rag(state):
        h = bot.insurance.run(state["plan"].get("search_query") or state["question"], k=2)
        return {"retrieved": h, "trace": [("Insurance RAG", "ChromaDB -> " + _fmt(h))]}

    def policy_rag(state):
        facts = state.get("facts")
        if facts and not facts["found"]:
            h = [x for x in bot.policy.run("register a new patient: health card and photo ID", k=3)
                 if x["doc_id"] == "registration_documents"][:1]
            return {"retrieved": h, "trace": [("Policy RAG", "patient not found -> registration policy: " + _fmt(h))]}
        h = bot.policy.run(state["plan"].get("search_query") or state["question"], k=2)
        return {"retrieved": h, "trace": [("Policy RAG", "ChromaDB -> " + _fmt(h))]}

    def clarify(state):
        """Vague question about one patient (no ID, no coverage type): ask for the missing fact, never guess."""
        answer, sources = bot.planner.clarify_answer()
        return {"hits": [], "answer": answer, "sources": sources,
                "trace": [("Planner/Router", "question too vague (no patient ID or coverage type) -> ask for it, no search")]}

    def writer(state):
        hits = sorted(state.get("retrieved", []), key=lambda x: -x["score"])
        if state.get("bad_draft"):  # demo of the reflection loop: the faulty draft replaces the LLM draft
            answer, sources = state["bad_draft"], bot.planner.number_sources(state.get("facts"), hits)
        else:
            answer, sources = bot.planner.write_answer(state["question"], state.get("facts"), hits)
        msg = f"Writer: drafted the answer from {len(sources)} source(s)" + (" (demo: faulty draft injected)" if state.get("bad_draft") else "")
        return {"hits": hits, "answer": answer, "sources": sources, "trace": [("Planner/Router", msg)]}

    def reflection(state):
        rep = bot.reflection.evaluate(state["answer"], state["sources"], state["question"])
        attempt = len(state.get("reports", [])) + 1
        msg = (f"attempt {attempt}: score={rep['score']} relevance={rep['relevance']} privacy={rep['privacy']} "
               f"passed={rep['passed']} {rep['feedback']}")
        return {"reports": [rep], "drafts": [(state["answer"], rep)], "trace": [("Reflection", msg)]}

    def revise(state):
        """LLM rewrite with the Reflection feedback; if the rewrite comes back empty, the Planner writes again."""
        rep = state["reports"][-1]
        answer = bot.reflection.revise(state["answer"], rep, state["sources"], state["question"])
        sources, trace = state["sources"], [("Reflection", "rewrite (LLM) with the feedback")]
        if not split_sentences(answer):
            answer, sources = bot.planner.write_answer(state["question"], state.get("facts"), state["hits"])
            trace = [("Planner/Router", "rewrote the answer from the verified sources")]
        return {"answer": answer, "sources": sources, "trace": trace}

    # ------------------------------------------------------------------ conditional routing
    def rag_nodes(plan):
        nodes = [n for n, use in (("insurance_rag", plan["use_insurance"]), ("policy_rag", plan["use_policy"])) if use]
        return nodes or ["insurance_rag", "policy_rag"]

    def route_after_planner(state):
        if state["plan"]["patient_id"]:
            return ["patient_lookup"]
        if state["plan"].get("needs_clarification"):
            return ["clarify"]
        return rag_nodes(state["plan"])

    def route_after_lookup(state):
        return rag_nodes(state["plan"])  # not found -> plan was changed to policy only

    def route_after_reflection(state):
        if state["reports"][-1]["passed"] or len(state["reports"]) > max_rev:
            return END
        return "revise"

    g = StateGraph(GraphState)
    for name, fn in (("planner", planner), ("patient_lookup", patient_lookup), ("insurance_rag", insurance_rag),
                     ("policy_rag", policy_rag), ("clarify", clarify), ("writer", writer), ("reflection", reflection), ("revise", revise)):
        g.add_node(name, fn)
    g.add_edge(START, "planner")
    g.add_conditional_edges("planner", route_after_planner, ["patient_lookup", "insurance_rag", "policy_rag", "clarify"])
    g.add_conditional_edges("patient_lookup", route_after_lookup, ["insurance_rag", "policy_rag"])
    g.add_edge("insurance_rag", "writer")
    g.add_edge("policy_rag", "writer")
    g.add_edge("writer", "reflection")
    g.add_edge("clarify", "reflection")
    g.add_conditional_edges("reflection", route_after_reflection, ["revise", END])
    g.add_edge("revise", "reflection")
    return g.compile()


if __name__ == "__main__":
    from pathlib import Path

    from agents import ReceptionAssistant
    mmd = ReceptionAssistant().graph.get_graph().draw_mermaid()
    out = Path(__file__).parent / "docs" / "diagrams" / "langgraph_flow.mmd"
    out.write_text(mmd, encoding="utf-8")
    print(mmd)
    print(f"saved {out}")
