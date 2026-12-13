"""Reflection agent (Role 4: Shiori Takeda): checks every draft before the user sees it.

Hybrid design: hard rules are checked by code (repeatable, cannot be talked out of a privacy rule); meaning is
checked by an LLM judge (Groq WORKER_MODEL through LangChain).

Metrics (all between 0 and 1)
- citation_coverage : (code) share of answer sentences that carry a [n] or [DB] citation
- faithfulness      : (LLM judge) share of cited sentences whose claim is supported by the cited source(s)
- relevance         : (LLM judge) 1 = the answer addresses the question, 0.5 = partly, 0 = off-topic.
                      The fixed "not in the knowledge base" answer gets 1 only if the sources really lack the answer.
- privacy           : (code) 1.0 if no patient PII (name, phone, address, postal code, birth date, card number)
- disclaimer        : (code) 1.0 if the answer ends with the "not a final ... decision" disclaimer
- score             : mean of citation_coverage, faithfulness, relevance and disclaimer
A draft passes when score >= 0.8 AND privacy == 1.0 AND relevance >= 0.5. Otherwise revise() asks the LLM
to rewrite it with the feedback (max 2 times; the LangGraph cycle reflection -> revise -> reflection).
Citations are normalised first (normalize_citations), so "... members. [1]" counts for the sentence
before the citation, exactly like "... members [1]."
The fixed sentence NOT_IN_KB ("The hospital knowledge base does not contain this information; ...") is an
honest "I don't know": it needs no citation (like the disclaimer).
"""
import json
import re

from llm import WORKER_MODEL, call_json, call_llm
from text_utils import CLARIFY, DISCLAIMER, NOT_IN_KB, split_sentences
from tools import load_patient_pii_values


CITE = r"\[(?:\d+|DB)\]"


def normalize_citations(answer):
    """Make LLM citation styles readable for the sentence-level check.

    - "[1, 2]" or "[1,DB]"      -> "[1][2]" / "[1][DB]"
    - "... members. [1] Next"  -> "... members [1]. Next"   (a citation written AFTER the period belongs to
      the sentence before it, not to the next sentence; LLMs often write it this way)
    """
    answer = re.sub(r"\[((?:\d+|DB)(?:\s*,\s*(?:\d+|DB))+)\]",
                    lambda m: "".join(f"[{x.strip()}]" for x in m.group(1).split(",")), answer)
    return re.sub(r"([.!?])((?:[ \t]*" + CITE + r")+)", lambda m: " " + m.group(2).strip() + m.group(1), answer)


def cited_numbers(answer):
    """Source numbers [n] that the answer actually cites (used by the UI to show only those sources)."""
    return {int(n) for n in re.findall(r"\[(\d+)\]", normalize_citations(answer or ""))}


def is_not_in_kb(sentence):
    return "does not contain this information" in sentence.lower()


def is_clarify(sentence):
    return CLARIFY[:40].lower() in sentence.lower()


def is_abstain(sentence):
    """Honest non-answers that need no citation: "not in the knowledge base" or "please give the patient ID"."""
    return is_not_in_kb(sentence) or is_clarify(sentence)


JUDGE_PROMPT = (
    "You are a strict reviewer of answers written for hospital reception staff. You get a question, numbered "
    "sources and a list of answer sentences with their citations. Reply ONLY with JSON: "
    '{"relevance": 0 | 0.5 | 1, "unsupported": [sentence numbers], "reason": string}. '
    "relevance: 1 if the answer addresses what the question asks, 0.5 if only partly, 0 if it is about something "
    "else. If the answer says the knowledge base does not contain the information, give relevance 1 only if the "
    "sources really do not answer the question, otherwise 0. unsupported: the numbers of cited sentences whose "
    "claim is NOT stated or directly implied by the source(s) they cite (judge meaning, not wording). "
    "If the answer assumes a fact about the patient that the question does not give (for example that the patient "
    "is uninsured, when no patient ID or coverage type is stated) and the right answer would change with that fact, "
    "give relevance 0. If the answer asks for the patient ID or coverage type, give relevance 1 only if the question "
    "really lacks them, otherwise 0. "
    "reason: one short sentence.")


CLARIFY_JUDGE_PROMPT = (
    "You check a hospital reception assistant. It did not answer the question; instead it asked staff for the "
    "patient ID or the patient's coverage type. Reply ONLY with JSON: {\"needed\": bool, \"reason\": string}. "
    "needed = true if the question is about a patient's case (cost, coverage, what to do for them) but gives no "
    "patient ID and no coverage type or situation, so any answer would be a guess. needed = false if the question "
    "already gives enough (a patient ID, a coverage type such as OHIP or uninsured, or it is a general rule question). "
    "reason: one short sentence.")


class ReflectionAgent:
    name = "Reflection"
    THRESHOLD = 0.8
    CARD_RE = re.compile(r"\b\d{10}(-[A-Z]{2})?\b")

    def __init__(self):
        self.pii = load_patient_pii_values()

    def mask(self, text):
        for v in self.pii:
            if len(v) > 4 and v in text:
                text = text.replace(v, "[removed]")
        return self.CARD_RE.sub("[removed]", text)

    def judge(self, question, cited, sources):
        """LLM judge: relevance of the answer + indexes of cited sentences that are not supported by their
        sources. Personal data is masked before the sentences are sent to the LLM."""
        cited = [self.mask(s) for s in cited]
        listing = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(cited)) or "(no cited sentences)"
        out = call_json(JUDGE_PROMPT, f"Question: {question}\n\nSources:\n{json.dumps(sources, indent=1)}\n\n"
                                      f"Answer sentences:\n{listing}", model=WORKER_MODEL)
        try:
            relevance = float(out.get("relevance", 0))
        except (TypeError, ValueError):
            relevance = 0.0
        relevance = min((0.0, 0.5, 1.0), key=lambda v: abs(v - relevance))
        bad = set()
        for n in out.get("unsupported") or []:
            try:
                bad.add(int(n) - 1)
            except (TypeError, ValueError):
                pass
        return relevance, sorted(i for i in bad if 0 <= i < len(cited)), str(out.get("reason", ""))

    def evaluate(self, answer, sources, question=""):
        """sources: dict like {"1": text, "2": text, "DB": text}"""
        answer = normalize_citations(answer)
        body = [s for s in split_sentences(answer) if not s.startswith("Note:")]
        abstain = [s for s in body if is_abstain(s)]
        body = [s for s in body if not is_abstain(s)]
        cited = [s for s in body if re.search(r"\[(\d+|DB)\]", s)]
        if body:
            citation = len(cited) / len(body)
        else:
            citation = 1.0 if abstain else 0.0  # an honest "not in the knowledge base" / "which patient?" needs no citation
        if not body and any(is_clarify(s) for s in abstain):
            # Clarification request: the judge only checks that asking was really needed (nothing to cite).
            out = call_json(CLARIFY_JUDGE_PROMPT, f"Question: {self.mask(question)}", model=WORKER_MODEL, max_tokens=150)
            relevance, bad, reason = (1.0 if out.get("needed") else 0.0), [], str(out.get("reason", ""))
        else:
            relevance, bad, reason = self.judge(question, cited + abstain, sources)
        unsupported = [cited[i] for i in bad if i < len(cited)]
        faithfulness = (len(cited) - len(unsupported)) / len(cited) if cited else (1.0 if abstain else 0.0)
        leaked = [v for v in self.pii if len(v) > 4 and v in answer]
        leaked += self.CARD_RE.findall(answer) and ["health card number"] or []
        privacy = 0.0 if leaked else 1.0
        disclaimer = 1.0 if "not a final" in answer.lower() else 0.0
        score = round((citation + faithfulness + relevance + disclaimer) / 4, 2)
        feedback = []
        if citation < 1:
            feedback.append("Some sentences have no citation.")
        if unsupported:
            feedback.append(f"{len(unsupported)} sentence(s) are not supported by the cited source.")
        if relevance < 1:
            feedback.append(f"The answer does not (fully) address the question ({reason}). If the sources do not "
                            f"answer it, reply only: {NOT_IN_KB} If the question does not say which patient or what "
                            f"coverage they have, reply only: {CLARIFY}")
        if leaked:
            feedback.append("Answer contains personal information that must be removed.")
        if not disclaimer:
            feedback.append("Add the disclaimer.")
        return {"citation_coverage": round(citation, 2), "faithfulness": round(faithfulness, 2),
                "relevance": relevance, "privacy": privacy, "disclaimer": disclaimer, "score": score,
                "passed": score >= self.THRESHOLD and privacy == 1.0 and relevance >= 0.5,
                "feedback": feedback, "unsupported": unsupported, "leaked": leaked, "judge_reason": reason}

    def revise(self, answer, report, sources, question=""):
        """Rewrite step (LLM): fix the problems listed in the report. PII is masked by code first, so the
        personal data is never sent back to the LLM."""
        answer = self.mask(answer)
        return call_llm(
            "You revise answers for hospital reception staff. Keep only claims supported by the "
            "numbered sources and answer the question that was asked. Write 3-6 short plain sentences (no lists), "
            "put a citation like [1] or [DB] before the period of every sentence, never include names, "
            "addresses, phone numbers, birth dates or health card numbers. If the sources do not answer the "
            f"question, reply only with: \"{NOT_IN_KB}\" End with: " + DISCLAIMER,
            f"Question: {question}\n\nSources:\n{json.dumps(sources, indent=1)}\n\nDraft:\n{answer}\n\n"
            f"Problems: {report['feedback']}",
            model=WORKER_MODEL).strip()
