"""Draws the UML sequence diagram (sequence_diagram.png/.svg). Run: python docs/diagrams/sequence_diagram.py
Same names as the architecture and component diagrams. Mermaid version: sequence_diagram.mmd"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
P = ["Reception staff", "UI (app.py)", "Planner/Router", "Patient Lookup", "Insurance RAG",
     "Policy RAG", "Reflection", "LLM API", "logs.db"]
X = {p: i * 1.6 for i, p in enumerate(P)}
# (from, to, label, kind) kind: call | return | self | note
M = [
    ("Reception staff", "UI (app.py)", "question", "call"),
    ("UI (app.py)", "Planner/Router", "ask(question)", "call"),
    ("Planner/Router", "LLM API", "plan JSON (gpt-oss-20b)  [LLM mode]", "call"),
    ("LLM API", "Planner/Router", "{patient_id, use_insurance, use_policy}", "return"),
    ("Planner/Router", "Planner/Router", "else: keyword rules", "self"),
    ("Planner/Router", "Patient Lookup", "patient_lookup(P-1017)  [opt: ID found]", "call"),
    ("Patient Lookup", "Planner/Router", "coverage facts (no PII)", "return"),
    ("Planner/Router", "Insurance RAG", "search_documents(q, insurance, k=2)  [opt]", "call"),
    ("Insurance RAG", "Planner/Router", "2 chunks + scores", "return"),
    ("Planner/Router", "Policy RAG", "search_documents(q, policy, k=2)  [opt]", "call"),
    ("Policy RAG", "Planner/Router", "2 chunks + scores", "return"),
    ("Planner/Router", "LLM API", "write cited answer (gpt-oss-120b)  [LLM mode]", "call"),
    ("LLM API", "Planner/Router", "draft with [n]/[DB]", "return"),
    ("Planner/Router", "Reflection", "evaluate(draft, sources)", "call"),
    ("Reflection", "Planner/Router", "scores, passed?, feedback", "return"),
    ("Planner/Router", "Reflection", "loop max 2: revise(draft, report)  [if not passed]", "call"),
    ("Reflection", "LLM API", "rewrite (gpt-oss-20b)  [LLM mode]", "call"),
    ("Reflection", "Planner/Router", "revised draft -> evaluate again", "return"),
    ("Planner/Router", "UI (app.py)", "answer, sources, scores, trace", "return"),
    ("UI (app.py)", "logs.db", "log_result()", "call"),
    ("UI (app.py)", "Reception staff", "show answer + sources + Reflection scores", "return"),
]
H = 0.55
fig_h = 1.6 + H * len(M)
fig, ax = plt.subplots(figsize=(16, fig_h * 0.62 + 1))
top = 0
for p in P:
    ax.add_patch(plt.Rectangle((X[p] - 0.7, top), 1.4, 0.7, fc="#e8f0fe", ec="#334155"))
    ax.text(X[p], top + 0.35, p, ha="center", va="center", fontsize=9, fontweight="bold")
    ax.plot([X[p], X[p]], [top + 0.7, top + 1.2 + H * len(M)], ls="--", c="#94a3b8", lw=0.8)
y = top + 1.2
for a, b, label, kind in M:
    if kind == "self":
        x = X[a]
        ax.annotate("", xy=(x + 0.02, y + 0.25), xytext=(x + 0.02, y - 0.05),
                    arrowprops=dict(arrowstyle="->", connectionstyle="bar,fraction=-0.6", color="#334155"))
        ax.text(x + 0.3, y + 0.12, label, fontsize=8, va="center")
        y += H * 0.4
    else:
        style = "-|>" if kind == "call" else "->"
        ls = "-" if kind == "call" else "--"
        ax.annotate("", xy=(X[b], y), xytext=(X[a], y),
                    arrowprops=dict(arrowstyle=style, color="#334155", ls=ls, lw=1))
        ax.text((X[a] + X[b]) / 2, y - 0.08, label, ha="center", va="bottom", fontsize=7.6,
                bbox=dict(fc="white", ec="none", pad=0.5))
    y += H
ax.set_xlim(-0.9, X[P[-1]] + 0.9)
ax.set_ylim(y + 0.2, -0.2)
ax.axis("off")
ax.set_title("UML sequence diagram: one reception question (solid = call, dashed = return)", fontsize=12)
fig.tight_layout()
fig.savefig(HERE / "sequence_diagram.png", dpi=160)
fig.savefig(HERE / "sequence_diagram.svg")
