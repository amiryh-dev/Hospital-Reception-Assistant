"""Small text helpers shared by the agents and the Reflection check."""
import re

DISCLAIMER = "Note: this is guidance for reception staff, not a final billing or medical decision."
STOP = set("a an the is are was were be to of for and or in on at by with what how do does did should "
           "can i we our my their this that it its from as if has have not no patient patients "
           "hospital staff they them he she his her when who which about".split())


def words(text):
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP and len(w) > 2}


def split_sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


# Fixed answer when the knowledge base does not answer the question (the Writer must use it word for word;
# the Reflection agent accepts it without a citation, but its LLM judge checks that the sources really lack the answer).
NOT_IN_KB = "The hospital knowledge base does not contain this information; please ask a supervisor."

# Fixed answer when the question is about one patient's case but gives neither a patient ID nor the coverage
# type, so the correct answer depends on facts we do not have (e.g. "Will they be charged?"). No guessing.
CLARIFY = ("The question does not say which patient or what coverage they have; please give the patient ID "
           "(for example P-1017) or the patient's coverage type (OHIP, UHIP, IFHP, out-of-province, travel insurance or uninsured).")
