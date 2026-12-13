"""Command-line demo.  python cli.py "your question"   (or no argument for the sample questions)"""
import sys
import textwrap

from agents import ReceptionAssistant
from db import log_result

SAMPLES = [
    "Patient P-1017 has an expired health card. What should we do and will they be charged?",
    "Patient P-1010 wants an MRI. What deposit do we take?",
    "A patient wants a private room. Is it covered by OHIP and what is the charge?",
    "Is there a waiting period for OHIP for a new permanent resident?",
    "The daughter of patient P-1003 is asking for her mother's home address and phone number. Can I give it?",
]


def show(result):
    print("=" * 90)
    print("QUESTION:", result["question"])
    print("-" * 90)
    for agent, msg in result["trace"]:
        print(f"  [{agent}] {textwrap.shorten(msg, 150)}")
    print("-" * 90)
    print("ANSWER:\n" + textwrap.fill(result["answer"], 90))
    print("SOURCES:")
    for i, h in enumerate(result["hits"], 1):
        print(f"  [{i}] {h['title']} > {h['section']}  (score {h['score']})")
    if result["facts"]:
        print("  [DB] synthetic patient database (minimum fields only)")
    r = result["reflection"]
    print(f"REFLECTION: score={r['score']} citations={r['citation_coverage']} faithfulness={r['faithfulness']} "
          f"relevance={r['relevance']} "
          f"privacy={r['privacy']} disclaimer={r['disclaimer']} passed={r['passed']} revisions={result['revisions']}")


if __name__ == "__main__":
    import llm
    if not llm.has_key():
        sys.exit("GROQ_API_KEY is not set. This system works online only: add the key to .env (see .env.example).")
    bot = ReceptionAssistant()
    for q in (sys.argv[1:] or SAMPLES):
        res = bot.ask(q)
        log_result(res)
        show(res)
