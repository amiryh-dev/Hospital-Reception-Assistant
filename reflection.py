"""Reflection agent (Role 4): checks every draft before the user sees it.

Metrics (all between 0 and 1)
- citation_coverage : share of answer sentences that carry a [n] or [DB] citation
- faithfulness      : share of cited sentences whose content words overlap >= 50% with the cited source
- privacy           : 1.0 if no patient PII (name, phone, address, postal code, birth date, card number)
- disclaimer        : 1.0 if the answer ends with the "not a final ... decision" disclaimer
- score             : mean of citation_coverage, faithfulness and disclaimer
A draft passes when score >= 0.8 AND privacy == 1.0. Otherwise revise() rewrites it (max 2 times).
Citations are normalised first (normalize_citations), so "... members. [1]" counts for the sentence
before the citation, exactly like "... members [1]."
"""
import json
import re

from llm import WORKER_MODEL, call_llm, llm_available
from text_utils import DISCLAIMER, split_sentences, words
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


class ReflectionAgent:
    name = "Reflection"
    THRESHOLD = 0.8
    CARD_RE = re.compile(r"\b\d{10}(-[A-Z]{2})?\b")

    def __init__(self):
        self.pii = load_patient_pii_values()

    def evaluate(self, answer, sources):
        """sources: dict like {"1": text, "2": text, "DB": text}"""
        answer = normalize_citations(answer)
        body = [s for s in split_sentences(answer) if not s.startswith("Note:")]
        cited = [s for s in body if re.search(r"\[(\d+|DB)\]", s)]
        citation = len(cited) / len(body) if body else 0.0
        supported = 0
        unsupported = []
        for s in cited:
            refs = re.findall(r"\[(\d+|DB)\]", s)
            src_words = set().union(*(words(sources.get(r, "")) for r in refs))
            sw = words(re.sub(r"\[(\d+|DB)\]", "", s))
            overlap = len(sw & src_words) / len(sw) if sw else 1.0
            if overlap >= 0.5:
                supported += 1
            else:
                unsupported.append(s)
        faithfulness = supported / len(cited) if cited else 0.0
        leaked = [v for v in self.pii if len(v) > 4 and v in answer]
        leaked += self.CARD_RE.findall(answer) and ["health card number"] or []
        privacy = 0.0 if leaked else 1.0
        disclaimer = 1.0 if "not a final" in answer.lower() else 0.0
        score = round((citation + faithfulness + disclaimer) / 3, 2)
        feedback = []
        if citation < 1:
            feedback.append("Some sentences have no citation.")
        if unsupported:
            feedback.append(f"{len(unsupported)} sentence(s) are not supported by the cited source.")
        if leaked:
            feedback.append("Answer contains personal information that must be removed.")
        if not disclaimer:
            feedback.append("Add the disclaimer.")
        return {"citation_coverage": round(citation, 2), "faithfulness": round(faithfulness, 2),
                "privacy": privacy, "disclaimer": disclaimer, "score": score,
                "passed": score >= self.THRESHOLD and privacy == 1.0,
                "feedback": feedback, "unsupported": unsupported, "leaked": leaked}

    def revise(self, answer, report, sources):
        """Rewrite step. With an LLM: ask it to fix the problems. Offline: remove bad sentences."""
        if llm_available():
            fixed = call_llm(
                "You revise answers for hospital reception staff. Keep only claims supported by the "
                "numbered sources, write 3-6 short plain sentences (no lists), put a citation like [1] or [DB] "
                "before the period of every sentence, never include names, "
                "addresses, phone numbers, birth dates or health card numbers, and end with: " + DISCLAIMER,
                f"Sources:\n{json.dumps(sources, indent=1)}\n\nDraft:\n{answer}\n\nProblems: {report['feedback']}",
                model=WORKER_MODEL)
            if fixed:
                return fixed
        keep = []
        for s in split_sentences(normalize_citations(answer)):
            if s.startswith("Note:") or s in report["unsupported"]:
                continue
            if not re.search(r"\[(\d+|DB)\]", s):
                continue
            for v in report["leaked"]:
                s = s.replace(v, "[removed]")
            s = self.CARD_RE.sub("[removed]", s)
            keep.append(s)
        return " ".join(keep + [DISCLAIMER])
