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
