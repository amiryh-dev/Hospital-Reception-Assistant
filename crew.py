"""CrewAI version of the same 5-agent design (hierarchical process: Planner manages the workers).

The assignment asks for CrewAI. This file wires the SAME tools (tools.py) and the SAME Reflection
checks (agents.py) into a CrewAI crew. It needs a Groq API key (free at console.groq.com) and `pip install -r requirements-crewai.txt`:
    export GROQ_API_KEY=...             python crew.py "your question"
    python crew.py --check              builds the crew and runs every tool once, no LLM call
Without a key, use cli.py / app.py, which run the same pipeline with rule-based fallbacks.

Status: --check passes (crew builds with CrewAI 1.x, all 4 tools return data). A live kickoff with a
real key has NOT been tested yet; see README "Troubleshooting" if CrewAI complains.
"""
import json
import os
import sys

from crewai import LLM, Agent, Crew, Process, Task
from crewai.tools import tool

from reflection import ReflectionAgent
from text_utils import DISCLAIMER, split_sentences
from tools import patient_lookup, search_documents

PLANNER_LLM = os.getenv("HRA_CREW_PLANNER", "groq/openai/gpt-oss-120b")
WORKER_LLM = os.getenv("HRA_CREW_WORKER", "groq/openai/gpt-oss-20b")


@tool("Patient coverage lookup")
def patient_lookup_tool(patient_id: str) -> str:
    """Return coverage type and card status for a patient ID like P-1017 (no personal details)."""
    return json.dumps(patient_lookup(patient_id))


@tool("Insurance rules search")
def insurance_search_tool(query: str) -> str:
    """Search OHIP / UHIP / IFHP rules. Returns chunks with their source titles."""
    return json.dumps([{k: h[k] for k in ("title", "section", "body")} for h in search_documents(query, "insurance")])


@tool("Hospital policy search")
def policy_search_tool(query: str) -> str:
    """Search hospital reception policies and PHIPA privacy rules."""
    return json.dumps([{k: h[k] for k in ("title", "section", "body")} for h in search_documents(query, "policy")])


_reflector = ReflectionAgent()


@tool("Reflection check")
def reflection_tool(answer: str) -> str:
    """Check a draft answer: every sentence cites a source in [brackets], no patient personal
    information, and the disclaimer is present. Returns {"passed": bool, "problems": [...]}."""
    leaked = [v for v in _reflector.pii if len(v) > 4 and v in answer]
    leaked += _reflector.CARD_RE.findall(answer)
    body = [s for s in split_sentences(answer) if "not a final" not in s.lower()]
    uncited = [s for s in body if "[" not in s]
    problems = []
    if leaked:
        problems.append("remove personal information (names, phones, addresses, birth dates, card numbers)")
    if uncited:
        problems.append(f"{len(uncited)} sentence(s) have no [source] citation")
    if "not a final" not in answer.lower():
        problems.append("add disclaimer: " + DISCLAIMER)
    return json.dumps({"passed": not problems, "problems": problems})


def build_crew():
    worker = LLM(model=WORKER_LLM, temperature=0, max_tokens=800)
    lookup = Agent(role="Patient Lookup Agent", goal="Get only the coverage facts reception needs.",
                   backstory="You query the synthetic patient database through a read-only tool.",
                   tools=[patient_lookup_tool], llm=worker, max_iter=3)
    insurance = Agent(role="Insurance RAG Agent", goal="Find the OHIP/UHIP/IFHP rule that answers the question.",
                      backstory="You only answer from retrieved insurance documents and cite them.",
                      tools=[insurance_search_tool], llm=worker, max_iter=3)
    policy = Agent(role="Policy RAG Agent", goal="Find the hospital policy that answers the question.",
                   backstory="You only answer from retrieved hospital policies and cite them.",
                   tools=[policy_search_tool], llm=worker, max_iter=3)
    reflection = Agent(role="Reflection Agent", goal="Check the draft for citations, faithfulness and privacy.",
                       backstory="You are a strict reviewer. You send the draft back if anything is wrong.",
                       tools=[reflection_tool], llm=worker, max_iter=3)
    planner = Agent(role="Planner/Router", goal="Plan the work, delegate to the right agents and write the final answer.",
                    backstory="You lead the reception assistant team.", allow_delegation=True,
                    llm=LLM(model=PLANNER_LLM, temperature=0, max_tokens=1200), max_iter=8)
    task = Task(description="Reception question: {question}\nUse only the agents you need. Every sentence must "
                            "cite its source title. Never show names, addresses, phones, birth dates or card "
                            "numbers. Ask the Reflection Agent to check the draft before finishing.",
                expected_output="3-6 sentence answer with a [source title] citation after every sentence, ending with: "
                                + DISCLAIMER)
    return Crew(agents=[lookup, insurance, policy, reflection], tasks=[task],
                process=Process.hierarchical, manager_agent=planner, verbose=True)


def check():
    """Offline smoke test: build the crew (no LLM call) and run each tool once."""
    os.environ.setdefault("GROQ_API_KEY", "not-used-by-check")
    crew = build_crew()
    print("crew built:", [a.role for a in crew.agents], "manager:", crew.manager_agent.role, crew.process)
    print("lookup    :", patient_lookup_tool.run(patient_id="P-1017"))
    print("insurance :", insurance_search_tool.run(query="OHIP waiting period")[:120], "...")
    print("policy    :", policy_search_tool.run(query="expired health card")[:120], "...")
    print("reflection:", reflection_tool.run(answer="Renew the card at ServiceOntario [Health card]. " + DISCLAIMER))
    print("check OK")


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        check()
        sys.exit(0)
    question = " ".join(sys.argv[1:]) or "Patient P-1017 has an expired health card. What should we do?"
    if not os.getenv("GROQ_API_KEY"):
        sys.exit("Set GROQ_API_KEY to run the CrewAI version (or use cli.py / app.py offline).")
    print(build_crew().kickoff(inputs={"question": question}))
