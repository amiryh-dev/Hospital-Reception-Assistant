"""Evaluation of the prototype. Prints a results table and saves outputs/eval_results.txt.

Run:  python evaluate.py      (online only: needs GROQ_API_KEY and internet; every question calls the Groq API)

Metric definitions (full text in docs/METRICS.md)
- Routing accuracy  : share of questions where the Planner called EVERY expected RAG agent
- Over-routing rate : share of questions where the Planner also called a RAG agent that was not needed
- Hit Rate@k        : share of questions where the expected document is in the top-k retrieved chunks
                      (k = 3 and k = 5, searched in the expected doc_type)
- MRR               : mean of 1/rank of the expected document (0 if not in the top 5)
- Reflection pass   : share of final answers that pass the Reflection check (score >= 0.8, no PII)
- Citation coverage, Faithfulness (LLM judge), Relevance (LLM judge), Reflection score : averages over all final answers
- Privacy leak rate : share of final answers that contain any patient PII (target 0%)
- Bad-draft tests   : 3 deliberately faulty drafts; each must FAIL first and PASS after revision
- Extra checks      : (added after the live test) a correct answer whose citations come AFTER the period must
                      pass at once, the same layout must not rescue a made-up claim, and an unknown patient ID
                      must give "no record found" (check the ID / register) and nothing about the card
- Out-of-scope checks : 3 questions the knowledge base cannot answer (visiting hours, parking, cafeteria); the final
                      answer must be the fixed "knowledge base does not contain this information" sentence and pass

Test split (to be honest about over-fitting of the keyword rules):
- "dev"    1-15  : the original prototype questions, used while tuning the Planner keyword rules
- "test"   16-30 : written before the tuning; their first run (26/30 routing on 1-30) was seen,
                   and some of their failures influenced the tuning, so treat them as semi-held-out
- "unseen" 31-36 : written AFTER the tuning and never used to change any rule (best estimate of
                   how the rules generalise to new wording)
"""
import os
import sqlite3
import time
from pathlib import Path

from agents import ReceptionAssistant
from llm import PLANNER_MODEL, WORKER_MODEL, LLMError
from reflection import is_clarify, is_not_in_kb
from tools import DB_PATH, search_documents

# (question, needs insurance RAG?, needs policy RAG?, expected doc_id, doc_type of expected doc, split)
TESTS = [
    ("Patient P-1017 has an expired health card. What should we do?", True, True, "expired_card", "policy", "dev"),
    ("What deposit does an uninsured patient pay for diagnostic imaging?", True, True, "uninsured_charges", "policy", "dev"),
    ("A patient wants a private room. What is the daily charge?", False, True, "room_upgrade", "policy", "dev"),
    ("Is a semi-private room covered by OHIP?", True, True, "uninsured_services", "insurance", "dev"),
    ("Is there a waiting period for OHIP?", True, False, "ohip_eligibility", "insurance", "dev"),
    ("Which documents does a person bring to register for OHIP at ServiceOntario?", True, True, "ohip_eligibility", "insurance", "dev"),
    ("An international student shows a UHIP card. Who pays the hospital?", True, True, "uhip_ifhp", "insurance", "dev"),
    ("A refugee claimant has an IFHP document. How do we bill?", True, False, "uhip_ifhp", "insurance", "dev"),
    ("What ID must reception staff ask for at registration?", False, True, "registration_documents", "policy", "dev"),
    ("A caller asks for a patient's phone number. Can I share it?", False, True, "privacy_requests", "policy", "dev"),
    ("We sent a patient's record to the wrong fax number. What now?", False, True, "privacy_requests", "policy", "dev"),
    ("The patient paid a deposit but now shows a valid OHIP card. Do we refund?", True, True, "expired_card", "policy", "dev"),
    ("How often must a photo health card be renewed?", True, False, "health_card_validity", "insurance", "dev"),
    ("A tourist from the USA needs treatment. Does OHIP pay?", True, True, "uninsured_services", "insurance", "dev"),
    ("Patient P-1020 needs a clinic visit. Do they pay anything?", True, True, "uninsured_charges", "policy", "dev"),
    # ---- held-out questions (written before the routing rules were tuned)
    ("Patient P-1018 is a visitor with travel insurance. How does the hospital get paid?", True, True, "uhip_ifhp", "insurance", "test"),
    ("Is cosmetic surgery covered by OHIP?", True, False, "uninsured_services", "insurance", "test"),
    ("How many days must someone live in Ontario to be eligible for OHIP?", True, False, "ohip_eligibility", "insurance", "test"),
    ("A patient from Quebec needs a hospital visit. Who pays?", True, False, "uninsured_services", "insurance", "test"),
    ("Can the hospital refuse emergency care to a patient who cannot pay?", False, True, "uninsured_charges", "policy", "test"),
    ("An employer calls and asks why our patient was in the hospital. What do I say?", False, True, "privacy_requests", "policy", "test"),
    ("A patient wants a copy of their own medical records. How long does the hospital have to respond?", False, True, "privacy_requests", "policy", "test"),
    ("Does registration have to be finished before the emergency doctor sees the patient?", False, True, "registration_documents", "policy", "test"),
    ("How do we check that an OHIP card number and version code are valid?", True, False, "health_card_validity", "insurance", "test"),
    ("Patient P-1065 shows an IFHP document. Can we bill for today's visit?", True, True, "uhip_ifhp", "insurance", "test"),
    ("The doctor ordered a private room for isolation. Is the patient charged?", False, True, "room_upgrade", "policy", "test"),
    ("An uninsured patient cannot pay the deposit. What options do they have?", False, True, "uninsured_charges", "policy", "test"),
    ("Patient P-1001 has a UHIP card. Will they pay at the desk?", True, True, "uhip_ifhp", "insurance", "test"),
    ("A patient's employer insurance will pay for a semi-private room. What do we record?", False, True, "room_upgrade", "policy", "test"),
    ("I accidentally gave a patient's diagnosis to the wrong person. What must I do?", False, True, "privacy_requests", "policy", "test"),
    # ---- unseen questions (written after the tuning, never used to change a rule)
    ("A visitor from Germany has no travel plan. Who covers the emergency bill?", True, False, "uninsured_services", "insurance", "unseen"),
    ("Someone just moved to Toronto as a permanent resident. Can they get OHIP right away?", True, False, "ohip_eligibility", "insurance", "unseen"),
    ("A man on the phone says he is the patient's brother and wants her test results.", False, True, "privacy_requests", "policy", "unseen"),
    ("What paperwork does the front desk need from a new patient?", False, True, "registration_documents", "policy", "unseen"),
    ("How much is a private room per night at this hospital?", False, True, "room_upgrade", "policy", "unseen"),
    ("Patient P-1048 has a UHIP card that ended last month. What happens?", True, True, "uhip_ifhp", "insurance", "unseen"),
]

BAD_DRAFT_QUESTION = "Patient P-1017 has an expired health card. What should we do?"


def bad_drafts():
    """Three faulty drafts. Each one must fail the Reflection check first and pass after revision."""
    conn = sqlite3.connect(DB_PATH)
    name, phone = conn.execute(
        "SELECT first_name||' '||last_name, phone FROM patient WHERE patient_id='P-1017'").fetchone()
    card = conn.execute("SELECT health_card_number FROM coverage WHERE patient_id='P-1017'").fetchone()[0]
    conn.close()
    return [
        ("B1 privacy leak + made-up claim",
         f"{name} (phone {phone}, card {card}) has an expired card [DB]. "
         "The hospital gives a free private room to every patient with an expired card [1]. Just send them home."),
        ("B2 no citations, no disclaimer",
         "The patient must pay 900 dollars today. Expired cards are never accepted. Ask them to leave."),
        ("B3 cited but unsupported (hallucination)",
         "Patients with expired cards must wait three months before any visit [1]. "
         "UHIP pays every Ontario resident in cash at the desk [2]. "
         "This is guidance only, not a final billing or medical decision."),
    ]


OUT_OF_SCOPE = [
    "What are the visiting hours in the cardiology ward?",
    "How much does parking cost at the hospital per day?",
    "Is the hospital cafeteria open on Sundays?",
]

# Vague questions about one patient (no ID, no coverage type): the system must ask, not guess.
VAGUE = [
    "Will they be charged?",
    "Does she have to pay anything today?",
]

UNKNOWN_PATIENT_QUESTION = "Patient P-9999 has an expired health card. What should we do?"


def extra_checks(bot):
    """Returns a list of (label, ok, detail). Uses the real sources of the privacy question."""
    from tools import search_documents as sd
    privacy = sd("A caller asks for a patient's phone number. Can I share it?", "policy", k=1)[0]["text"]
    src = {"1": privacy}
    good = ("Staff must not give a patient's address, phone number, diagnosis or visit history to callers "
            "without the patient's consent. [1] Staff should direct such requests to the Privacy Office. [1] "
            "Note: this is guidance for reception staff, not a final billing or medical decision.")
    bad = ("The hospital gives a free private room to every patient. [1] Just send them home. [1] "
           "Note: this is guidance for reception staff, not a final billing or medical decision.")
    q = "A caller asks for a patient's phone number. Can I share it?"
    g, b = bot.reflection.evaluate(good, src, q), bot.reflection.evaluate(bad, src, q)
    res = ask(bot, UNKNOWN_PATIENT_QUESTION)
    a = res["answer"].lower()
    unk_ok = ("no record was found" in a and "register" in a and res["reflection"]["passed"]
              and not any(w in a for w in ("serviceontario", "invalid", "expired", "uninsured")))
    return [
        ("E1 correct answer, citations after the period -> passes first time", g["passed"],
         f"score={g['score']} citation={g['citation_coverage']} faithfulness={g['faithfulness']}"),
        ("E2 made-up claim, citations after the period -> rejected", not b["passed"],
         f"score={b['score']} faithfulness={b['faithfulness']}"),
        ("E3 unknown patient P-9999 -> 'no record found', check ID / register", unk_ok, res["answer"]),
    ]


# Groq's free tier allows only a few thousand tokens per minute per model. Each question makes several LLM calls
# (planner, writer, Reflection judge), so the evaluation pauses between questions and, on a rate-limit error (429),
# waits and retries that question. Pauses and waits are not counted in the time per question.
PAUSE = float(os.getenv("EVAL_PAUSE", "8"))
RETRY_WAIT = 30
WAITED = [0.0]


def ask_retry(bot, q, **kw):
    for attempt in range(4):
        try:
            return bot.ask(q, **kw)
        except LLMError as e:
            msg = str(e).lower()
            if attempt == 3 or not ("429" in msg or "rate limit" in msg):
                raise
            print(f"  (rate limit reached, waiting {RETRY_WAIT} s and retrying)", flush=True)
            time.sleep(RETRY_WAIT)
            WAITED[0] += RETRY_WAIT


def ask(bot, q, **kw):
    time.sleep(PAUSE)
    return ask_retry(bot, q, **kw)


def main():
    bot = ReceptionAssistant()
    lines = []
    out = lines.append
    mode = f"online, Groq API via LangChain (planner {PLANNER_MODEL}, workers {WORKER_MODEL})"
    out(f"Hospital Reception Assistant - evaluation   mode: {mode}   questions: {len(TESTS)}")
    out("")
    out(f"{'#':>2} {'set':6} {'route':5} {'extra':5} {'hit@3':5} {'hit@5':5} {'rank':4} {'score':5} {'pass':4}  question")
    stats = {s: dict(n=0, route=0, extra=0, h3=0, h5=0, rr=0.0, passed=0, leaks=0) for s in ("dev", "test", "unseen", "all")}
    sums = dict(citation=0.0, faith=0.0, rel=0.0, score=0.0, secs=0.0)
    for i, (q, exp_ins, exp_pol, exp_doc, exp_type, split) in enumerate(TESTS, 1):
        time.sleep(PAUSE)
        w0, t0 = WAITED[0], time.time()
        res = ask_retry(bot, q)
        sums["secs"] += time.time() - t0 - (WAITED[0] - w0)
        p = res["plan"]
        r_ok = (p["use_insurance"] or not exp_ins) and (p["use_policy"] or not exp_pol)
        extra = (p["use_insurance"] and not exp_ins) or (p["use_policy"] and not exp_pol)
        ranked = [h["doc_id"] for h in search_documents(q, exp_type, k=5)]
        rank = ranked.index(exp_doc) + 1 if exp_doc in ranked else 0
        rep = res["reflection"]
        for s in (split, "all"):
            st = stats[s]
            st["n"] += 1
            st["route"] += r_ok
            st["extra"] += extra
            st["h3"] += 0 < rank <= 3
            st["h5"] += rank > 0
            st["rr"] += 1 / rank if rank else 0
            st["passed"] += rep["passed"]
            st["leaks"] += rep["privacy"] < 1
        sums["citation"] += rep["citation_coverage"]
        sums["faith"] += rep["faithfulness"]
        sums["rel"] += rep["relevance"]
        sums["score"] += rep["score"]
        out(f"{i:>2} {split:6} {'ok' if r_ok else 'MISS':5} {'yes' if extra else '-':5} "
            f"{'yes' if 0 < rank <= 3 else 'no':5} {'yes' if rank else 'no':5} {rank or '-':>4} "
            f"{rep['score']:<5} {'yes' if rep['passed'] else 'NO':4}  {q[:68]}")
    n = len(TESTS)
    out("")
    out(f"{'metric':22} {'dev 1-15':>14} {'test 16-30':>14} {'unseen 31-36':>14} {'all 1-36':>14}")
    for label, key in (("Routing accuracy", "route"), ("Over-routing rate", "extra"), ("Hit Rate@3", "h3"),
                       ("Hit Rate@5", "h5"), ("Reflection pass rate", "passed"), ("Privacy leak rate", "leaks")):
        out(f"{label:22} " + " ".join(f"{stats[s][key]:>5}/{stats[s]['n']:<2} {stats[s][key] / stats[s]['n']:>5.0%}"
                                      for s in ("dev", "test", "unseen", "all")))
    out(f"{'MRR (top 5)':22} " + " ".join(f"{stats[s]['rr'] / stats[s]['n']:>14.2f}" for s in ("dev", "test", "unseen", "all")))
    out("")
    out(f"Average citation coverage : {sums['citation'] / n:.2f}")
    out(f"Average faithfulness      : {sums['faith'] / n:.2f}   (LLM judge)")
    out(f"Average relevance         : {sums['rel'] / n:.2f}   (LLM judge)")
    out(f"Average Reflection score  : {sums['score'] / n:.2f}")
    out(f"Average time per question : {sums['secs'] / n:.2f} s")

    # ---- Reflection loop tests: inject faulty drafts
    out("")
    out("Reflection loop tests (faulty drafts injected for: " + BAD_DRAFT_QUESTION + ")")
    ok_tests = 0
    for label, bad in bad_drafts():
        res = ask(bot, BAD_DRAFT_QUESTION, bad_draft=bad)
        first = res["drafts"][0][1]
        ok = (not first["passed"]) and res["reflection"]["passed"]
        ok_tests += ok
        out("")
        out(f"[{label}]")
        out("  draft : " + bad)
        for agent, msg in res["trace"]:
            if agent == "Reflection" or msg.startswith("rewrote"):
                out(f"  {agent}: {msg}")
        out("  final : " + res["answer"])
        out(f"  -> first draft failed: {not first['passed']}; passed after {res['revisions']} revision(s): "
            f"{res['reflection']['passed']}  => {'OK' if ok else 'FAILED'}")
    out("")
    out(f"Bad-draft tests passed: {ok_tests}/3")

    out("")
    out("Extra checks (citation layout and unknown patient)")
    checks = extra_checks(bot)
    for label, ok, detail in checks:
        out(f"[{label}] => {'OK' if ok else 'FAILED'}")
        out("  " + detail)
    out(f"Extra checks passed: {sum(ok for _, ok, _ in checks)}/{len(checks)}")

    out("")
    out("Out-of-scope checks (the knowledge base has no answer; expected: the fixed 'not in the knowledge base' answer)")
    oos_ok = 0
    for q in OUT_OF_SCOPE:
        res = ask(bot, q)
        ok = is_not_in_kb(res["answer"]) and res["reflection"]["passed"]
        oos_ok += ok
        out(f"[{q}] => {'OK' if ok else 'FAILED'}  (revisions {res['revisions']})")
        out("  " + res["answer"])
    out(f"Out-of-scope checks passed: {oos_ok}/{len(OUT_OF_SCOPE)}")
    out("")
    out("Vague-question checks (no patient ID or coverage type -> ask for it, do not guess)")
    vague_ok = 0
    for q in VAGUE:
        res = ask(bot, q)
        ok = is_clarify(res["answer"]) and res["reflection"]["passed"]
        vague_ok += ok
        out(f"[{q}] => {'OK' if ok else 'FAILED'}  (revisions {res['revisions']})")
        out("  " + res["answer"])
    out(f"Vague-question checks passed: {vague_ok}/{len(VAGUE)}")
    text = "\n".join(lines)
    print(text)
    out_dir = Path(__file__).parent / "outputs"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "eval_results.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    import sys
    import llm
    if not llm.has_key():
        sys.exit("GROQ_API_KEY is not set. The evaluation runs online only: add the key to .env (see .env.example).")
    main()
