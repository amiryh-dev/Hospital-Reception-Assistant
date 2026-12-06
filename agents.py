"""The 5 agents of the Hospital Reception Assistant (two levels: Planner -> workers).

Level 1  Planner/Router   : understands the question, picks workers, writes the final answer
Level 2  PatientLookup    : tool = read-only SQL lookup (minimum necessary fields)
         InsuranceRAG     : tool = ChromaDB search over OHIP / UHIP / IFHP documents
         PolicyRAG        : tool = ChromaDB search over hospital policies + PHIPA
         Reflection       : checks citations, faithfulness, privacy, disclaimer; asks for a rewrite
                            (implemented in reflection.py)
"""
import json
import re

from llm import PLANNER_MODEL, WORKER_MODEL, call_llm, llm_available
from reflection import ReflectionAgent
from text_utils import DISCLAIMER, split_sentences, words
from tools import find_patient_id, patient_lookup, search_documents


# --------------------------------------------------------------------------- Level 2 workers
class PatientLookupAgent:
    name = "Patient Lookup"

    def run(self, patient_id):
        return patient_lookup(patient_id)

    @staticmethod
    def to_sentence(facts):
        if not facts.get("found"):
            return f"No record was found for patient {facts['patient_id']} [DB]."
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
    def __init__(self, name, doc_type):
        self.name, self.doc_type = name, doc_type

    def run(self, query, k=3):
        return search_documents(query, self.doc_type, k=k)


# --------------------------------------------------------------------------- Level 1 planner
# Keyword rules for offline routing. Kept small and readable on purpose; every word is a lower-case token.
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

    @staticmethod
    def _rules(question, pid):
        q = {w.lower() for w in re.findall(r"[A-Za-z]+", question)}
        use_ins = bool(q & INSURANCE_WORDS)
        use_pol = bool(q & POLICY_WORDS)
        if pid:  # a question about one patient needs their coverage rules AND the desk procedure
            use_ins = use_pol = True
        if not use_ins and not use_pol:  # unknown topic: ask both RAG agents (safe default)
            use_ins = use_pol = True
        return use_ins, use_pol

    def plan(self, question):
        pid = find_patient_id(question)
        if llm_available():
            out = call_llm(
                "You route questions at a hospital reception desk in Ontario. Reply ONLY with JSON: "
                '{"patient_id": string|null, "use_insurance": bool, "use_policy": bool, '
                '"search_query": string}. use_insurance = OHIP/UHIP/IFHP/travel insurance/coverage and '
                "eligibility rules; use_policy = hospital procedures: deposits, charges, billing, rooms, "
                "registration, privacy requests. If a patient ID like P-1017 appears, set both to true. "
                "search_query = the question rewritten as a short search phrase.",
                question, model=WORKER_MODEL, max_tokens=200)
            try:
                p = json.loads(out[out.index("{"): out.rindex("}") + 1])
                plan = {"patient_id": pid or p.get("patient_id"),
                        "use_insurance": bool(p.get("use_insurance")),
                        "use_policy": bool(p.get("use_policy")),
                        "search_query": str(p.get("search_query") or question),
                        "mode": "llm"}
                if plan["patient_id"] and not find_patient_id(str(plan["patient_id"])):
                    plan["patient_id"] = None  # never trust an ID the LLM invented
                if plan["patient_id"]:
                    plan["use_insurance"] = plan["use_policy"] = True
                if not plan["use_insurance"] and not plan["use_policy"]:
                    plan["use_insurance"] = plan["use_policy"] = True
                return plan
            except Exception:
                pass  # bad JSON -> fall back to the keyword rules below
        use_ins, use_pol = self._rules(question, pid)
        return {"patient_id": pid, "use_insurance": use_ins, "use_policy": use_pol,
                "search_query": question, "mode": "rules"}

    def write_answer(self, question, facts, hits):
        """hits: list of chunks, numbered 1..n. Returns (answer, sources dict)."""
        sources = {str(i + 1): h["text"] for i, h in enumerate(hits)}
        if facts:
            sources["DB"] = PatientLookupAgent.to_sentence(facts)
        if llm_available():
            out = call_llm(
                "You help hospital reception staff in Ontario. Answer in 3-6 short sentences using ONLY "
                "the numbered sources. Put a citation like [1] or [DB] at the end of every sentence. Never "
                "include names, addresses, phone numbers, birth dates or health card numbers. End with: "
                + DISCLAIMER,
                f"Question: {question}\n\nSources:\n{json.dumps(sources, indent=1)}")
            if out:
                return out.strip(), sources
        # Offline: extractive answer = best sentences from the top chunks, each with its citation.
        qw = words(question)
        if facts and facts.get("found"):
            qw |= words(facts.get("card_status", "") + " " + facts.get("coverage_type", ""))
            if facts.get("coverage_type") == "UNINSURED":
                qw |= {"uninsured", "deposit"}
        parts = [sources["DB"]] if facts else []
        for i, h in enumerate(hits):
            if h["score"] < 0.25:
                continue
            body = h["body"]
            ranked = sorted(split_sentences(body), key=lambda s: -len(words(s) & qw))
            take = 2 if i == 0 else 1
            for s in ranked[:take]:
                if len(words(s) & qw) == 0 and i > 0:
                    continue
                parts.append(f"{s.rstrip('.')} [{i + 1}].")
        if len(parts) == (1 if facts else 0):
            parts.append("I could not find a matching rule in the knowledge base; please ask a supervisor.")
        return " ".join(parts + [DISCLAIMER]), sources


# --------------------------------------------------------------------------- orchestration
class ReceptionAssistant:
    MAX_REVISIONS = 2

    def __init__(self):
        self.planner = Planner()
        self.lookup = PatientLookupAgent()
        self.insurance = RAGAgent("Insurance RAG", "insurance")
        self.policy = RAGAgent("Policy RAG", "policy")
        self.reflection = ReflectionAgent()

    def ask(self, question, bad_draft=None):
        trace = []
        plan = self.planner.plan(question)
        trace.append(("Planner/Router", f"plan ({plan['mode']}): " + json.dumps(
            {k: plan[k] for k in ("patient_id", "use_insurance", "use_policy")})))
        facts = None
        if plan["patient_id"]:
            facts = self.lookup.run(plan["patient_id"])
            trace.append(("Patient Lookup", f"SQL tool -> {facts}"))
        query = plan.get("search_query") or question
        hits = []
        if plan["use_insurance"]:
            h = self.insurance.run(query, k=2)
            hits += h
            trace.append(("Insurance RAG", "ChromaDB -> " + ", ".join(f"{x['chunk_id']} ({x['score']})" for x in h)))
        if plan["use_policy"]:
            h = self.policy.run(query, k=2)
            hits += h
            trace.append(("Policy RAG", "ChromaDB -> " + ", ".join(f"{x['chunk_id']} ({x['score']})" for x in h)))
        hits.sort(key=lambda x: -x["score"])
        answer, sources = self.planner.write_answer(question, facts, hits)
        if bad_draft:  # used to demonstrate the reflection loop
            answer = bad_draft
        reports, drafts = [], []
        for attempt in range(self.MAX_REVISIONS + 1):
            rep = self.reflection.evaluate(answer, sources)
            reports.append(rep)
            drafts.append((answer, rep))
            trace.append(("Reflection", f"attempt {attempt + 1}: score={rep['score']} privacy={rep['privacy']} "
                                        f"passed={rep['passed']} {rep['feedback']}"))
            if rep["passed"] or attempt == self.MAX_REVISIONS:
                break
            answer = self.reflection.revise(answer, rep, sources)
            if len(split_sentences(answer)) <= 1:  # nothing trustworthy left -> Planner rewrites from sources
                answer, sources = self.planner.write_answer(question, facts, hits)
                trace.append(("Planner/Router", "rewrote the answer from the verified sources"))
        return {"question": question, "plan": plan, "facts": facts, "hits": hits, "answer": answer,
                "sources": sources, "reflection": reports[-1], "revisions": len(reports) - 1, "drafts": drafts,
                "trace": trace}
