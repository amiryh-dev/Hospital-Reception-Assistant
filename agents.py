"""The 5 agents of the Hospital Reception Assistant (two levels: Planner -> workers).

Level 1  Planner/Router   : understands the question, picks workers (conditional routing), writes the answer
Level 2  PatientLookup    : tool = read-only SQL lookup (LangChain tool; the LLM makes the tool call)
         InsuranceRAG     : tool = ChromaDB search over OHIP / UHIP / IFHP documents (LangChain tool)
         PolicyRAG        : tool = ChromaDB search over hospital policies + PHIPA (LangChain tool)
         Reflection       : checks citations, faithfulness, privacy, disclaimer; asks for a rewrite
                            (implemented in reflection.py)
The agents are wired together as a LangGraph StateGraph in graph.py; ReceptionAssistant.ask() runs it.
"""
import json
import re

from llm import PLANNER_MODEL, WORKER_MODEL, call_json, call_llm, call_tool
from reflection import ReflectionAgent
from text_utils import CLARIFY, DISCLAIMER, NOT_IN_KB, split_sentences, words
from tools import find_patient_id, insurance_search_tool, patient_lookup_tool, policy_search_tool


# --------------------------------------------------------------------------- Level 2 workers
class PatientLookupAgent:
    """Tool-using agent. The worker LLM is given the patient_lookup_tool (LangChain bind_tools) and must
    produce the tool call itself; the ID it chooses is checked against the ID the Planner found in the
    question (never trust an LLM-made ID). If they differ, the tool runs with the Planner's ID."""
    name = "Patient Lookup"
    tool = patient_lookup_tool

    def run(self, patient_id, question=None):
        how = "tool call with the Planner's ID (LLM chose another ID)"
        if question:
            call = call_tool("You are the Patient Lookup agent at a hospital reception desk. Call the "
                             "patient_lookup_tool with the patient ID from the question.",
                             question, [self.tool], model=WORKER_MODEL)
            if call and find_patient_id(str(call["args"].get("patient_id", ""))) == patient_id:
                how = "LLM tool call"
        facts = self.tool.invoke({"patient_id": patient_id})
        return facts, how

    @staticmethod
    def to_sentence(facts):
        if not facts.get("found"):
            return (f"No record was found for patient {facts['patient_id']} in the hospital database; staff should "
                    f"check the ID with the patient or register them as a new patient [DB].")
        ctype = facts["coverage_type"].replace("_", " ").title().replace("Ohip", "OHIP") \
            .replace("Uhip", "UHIP").replace("Ifhp", "IFHP")
        if facts["coverage_type"] == "UNINSURED":
            return f"Patient {facts['patient_id']} has no recorded insurance coverage (uninsured) [DB]."
        s = f"Patient {facts['patient_id']} has {ctype} coverage"
        if facts.get("insurer"):
            s += f" through {facts['insurer']}"
        s += f", and the card/policy is {facts['card_status']} (expiry {facts['card_expiry']}) [DB]."
        return s


class RAGAgent:
    """Naive RAG worker: one LangChain tool call that searches ChromaDB in its own doc_type."""
    TOOLS = {"insurance": insurance_search_tool, "policy": policy_search_tool}

    def __init__(self, name, doc_type):
        self.name, self.doc_type = name, doc_type
        self.tool = self.TOOLS[doc_type]

    def run(self, query, k=3):
        return self.tool.invoke({"query": query, "k": k})


# --------------------------------------------------------------------------- Level 1 planner
# Keyword safety net for routing: the LLM plan is merged with these rules (a RAG agent is called if the LLM OR the
# rules ask for it), because the LLM alone missed a needed agent on 7 of 36 evaluation questions.
INSURANCE_WORDS = {"ohip", "uhip", "ifhp", "insurance", "insured", "uninsured", "cover", "covered",
                   "coverage", "eligible", "eligibility", "waiting", "resident", "residents", "travel",
                   "province", "quebec", "tourist", "visitor", "non", "refugee", "student", "renew",
                   "valid", "expired", "card", "version", "cosmetic"}
POLICY_WORDS = {"policy", "deposit", "charge", "charged", "fee", "cost", "pay", "pays", "paid", "bill",
                "billing", "invoice", "refund", "room", "private", "semi", "form", "procedure", "privacy",
                "address", "phone", "family", "daughter", "son", "employer", "caller", "calls", "request",
                "consent", "share", "fax", "record", "records", "breach", "wrong", "accidentally", "mistake",
                "diagnosis", "documents", "registration", "register", "emergency", "id", "upgrade",
                "isolation", "desk", "visit", "clinic", "imaging", "mri"}


class Planner:
    name = "Planner/Router"

    def plan(self, question):
        pid = find_patient_id(question)
        p = call_json(
            "You route questions at a hospital reception desk in Ontario. Reply ONLY with JSON: "
            '{"patient_id": string|null, "use_insurance": bool, "use_policy": bool, '
            '"search_query": string, "needs_clarification": bool}. use_insurance = OHIP/UHIP/IFHP/travel insurance/coverage and '
            "eligibility rules; use_policy = hospital procedures: deposits, charges, billing, rooms, "
            "registration, privacy requests. If a patient ID like P-1017 appears, set both to true. "
            "search_query = the question rewritten as a short search phrase. needs_clarification = true only "
            "if the question asks about one specific patient's case (e.g. 'will they be charged?', 'does she "
            "pay?') but gives NO patient ID and NOT enough about the patient (coverage type such as OHIP, "
            "UHIP, IFHP, out-of-province, travel insurance, uninsured, or the situation) to answer it, so the "
            "answer would depend on a guess. General rule questions ('Is a semi-private room covered by OHIP?', "
            "'What deposit does an uninsured patient pay?') are false.",
            question, model=WORKER_MODEL, max_tokens=200)
        plan = {"patient_id": pid,  # only an ID that really is in the question (never one the LLM invented)
                "use_insurance": bool(p.get("use_insurance")),
                "use_policy": bool(p.get("use_policy")),
                "search_query": str(p.get("search_query") or question),
                "needs_clarification": bool(p.get("needs_clarification")) and not pid,
                "mode": "llm"}
        q = {w.lower() for w in re.findall(r"[A-Za-z]+", question)}
        plan["use_insurance"] = plan["use_insurance"] or bool(q & INSURANCE_WORDS)
        plan["use_policy"] = plan["use_policy"] or bool(q & POLICY_WORDS)
        if pid:  # a question about one patient needs their coverage rules AND the desk procedure
            plan["use_insurance"] = plan["use_policy"] = True
        if not plan["use_insurance"] and not plan["use_policy"]:  # unknown topic: ask both RAG agents
            plan["use_insurance"] = plan["use_policy"] = True
        return plan

    @staticmethod
    def number_sources(facts, hits):
        """Numbered sources {"1": chunk, ..., "DB": patient fact sentence} that every citation refers to."""
        sources = {str(i + 1): h["text"] for i, h in enumerate(hits)}
        if facts:
            sources["DB"] = PatientLookupAgent.to_sentence(facts)
        return sources

    @staticmethod
    def not_found_answer(facts, hits):
        """Unknown patient ID: fixed, deterministic answer (no LLM), so it can never claim the card is invalid or
        send the patient to ServiceOntario. It only says "not found" and how to register a new patient."""
        sources = Planner.number_sources(facts, hits)
        qw = words("ask every patient for a valid government health card and one photo ID")
        parts = [sources["DB"]]
        for i, h in enumerate(hits):
            for s in sorted(split_sentences(h["body"]), key=lambda s: -len(words(s) & qw))[:2]:
                parts.append(f"{s.rstrip('.')} [{i + 1}].")
        return " ".join(parts + [DISCLAIMER]), sources

    @staticmethod
    def clarify_answer():
        """Fixed answer (no LLM) when the Planner found the question too vague to answer without guessing."""
        return f"{CLARIFY} {DISCLAIMER}", {}

    def write_answer(self, question, facts, hits):
        """hits: list of chunks, numbered 1..n. Returns (answer, sources dict). Writer node, PLANNER_MODEL."""
        if facts and not facts.get("found"):
            return self.not_found_answer(facts, hits)
        sources = self.number_sources(facts, hits)
        out = call_llm(
            "You help hospital reception staff in Ontario. Answer in 3-6 short plain sentences (no lists, "
            "no headings) using ONLY facts stated in the numbered sources, and reuse the sources' own "
            "wording where you can. Do not add advice, examples or general knowledge that is not in a "
            "source. Put a citation like [1] or [DB] before the period of every sentence (\"... 30 days [1].\"). "
            "Never include names, addresses, phone numbers, birth dates or health card numbers. "
            "If the sources do not answer the question, reply with exactly this one sentence and nothing "
            f"else before the note: \"{NOT_IN_KB}\" End with: " + DISCLAIMER,
            f"Question: {question}\n\nSources:\n{json.dumps(sources, indent=1)}")
        return out.strip(), sources


# --------------------------------------------------------------------------- orchestration
class ReceptionAssistant:
    """Holds the 5 agents and the compiled LangGraph (graph.py). ask() runs one question through it."""
    MAX_REVISIONS = 2

    def __init__(self):
        from graph import build_graph  # local import: graph.py imports the agent classes above
        self.planner = Planner()
        self.lookup = PatientLookupAgent()
        self.insurance = RAGAgent("Insurance RAG", "insurance")
        self.policy = RAGAgent("Policy RAG", "policy")
        self.reflection = ReflectionAgent()
        self.graph = build_graph(self)

    def ask(self, question, bad_draft=None):
        state = self.graph.invoke({"question": question, "bad_draft": bad_draft})
        return {"question": question, "plan": state["plan"], "facts": state.get("facts"),
                "hits": state["hits"], "answer": state["answer"], "sources": state["sources"],
                "reflection": state["reports"][-1], "revisions": len(state["reports"]) - 1,
                "drafts": state["drafts"], "trace": state["trace"]}
