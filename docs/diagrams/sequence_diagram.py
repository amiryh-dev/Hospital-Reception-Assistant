"""Draws the UML sequence diagram (sequence_diagram.png/.svg). Run: python docs/diagrams/sequence_diagram.py
Same names as the architecture and component diagrams. Mermaid version: sequence_diagram.mmd"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
P = ["Reception staff", "UI (app.py)", "LangGraph\n(graph.py)", "Planner/Router", "Patient Lookup", "Insurance RAG",
     "Policy RAG", "Reflection", "LLM API\n(ChatGroq)", "logs.db"]
G, LLM = "LangGraph\n(graph.py)", "LLM API\n(ChatGroq)"
X = {p: i * 1.6 for i, p in enumerate(P)}
# (from, to, label, kind) kind: call | return | self
M = [
    ("Reception staff", "UI (app.py)", "question", "call"),
    ("UI (app.py)", G, "graph.invoke({question})", "call"),
    (G, "Planner/Router", "planner node", "call"),
    ("Planner/Router", LLM, "plan JSON (gpt-oss-20b)", "call"),
    (LLM, "Planner/Router", "{patient_id, use_insurance, use_policy}", "return"),
    ("Planner/Router", G, "plan (merged with keyword rules)", "return"),
    (G, G, "conditional edge: route_after_planner", "self"),
    (G, "Patient Lookup", "patient_lookup node  [opt: ID found]", "call"),
    ("Patient Lookup", LLM, "bind_tools([patient_lookup_tool])", "call"),
    (LLM, "Patient Lookup", "tool call patient_lookup_tool(P-1017)", "return"),
    ("Patient Lookup", "Patient Lookup", "ID checked; tool runs read-only SQL", "self"),
    ("Patient Lookup", G, "coverage facts (no PII)", "return"),
    (G, "Insurance RAG", "insurance_rag node  [par, opt]", "call"),
    (G, "Policy RAG", "policy_rag node  [par, opt]", "call"),
    ("Insurance RAG", G, "2 chunks + scores (Chroma tool)", "return"),
    ("Policy RAG", G, "2 chunks + scores (Chroma tool)", "return"),
    (G, "Planner/Router", "writer node", "call"),
    ("Planner/Router", LLM, "write cited answer (gpt-oss-120b)", "call"),
    (LLM, "Planner/Router", "draft with [n]/[DB]", "return"),
    ("Planner/Router", G, "draft + numbered sources", "return"),
    (G, "Reflection", "reflection node: evaluate(question, draft, sources)", "call"),
    ("Reflection", "Reflection", "code checks: citations, privacy, disclaimer", "self"),
    ("Reflection", LLM, "LLM judge: relevance + support (gpt-oss-20b)", "call"),
    (LLM, "Reflection", "{relevance, unsupported}", "return"),
    ("Reflection", G, "scores, passed?, feedback", "return"),
    (G, "Reflection", "loop max 2: revise node  [if not passed]", "call"),
    ("Reflection", LLM, "rewrite (gpt-oss-20b)", "call"),
    ("Reflection", G, "revised draft -> reflection node again", "return"),
    (G, "UI (app.py)", "END: answer, sources, scores, trace", "return"),
    ("UI (app.py)", "logs.db", "log_result()", "call"),
    ("UI (app.py)", "Reception staff", "show answer + sources + Reflection scores", "return"),
]
H = 0.55
fig_h = 1.6 + H * len(M)
fig, ax = plt.subplots(figsize=(17.5, fig_h * 0.62 + 1))
top = 0
for p in P:
    ax.add_patch(plt.Rectangle((X[p] - 0.7, top), 1.4, 0.7, fc="#e8f0fe", ec="#334155"))
    ax.text(X[p], top + 0.35, p, ha="center", va="center", fontsize=8.5, fontweight="bold")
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
ax.set_title("UML sequence diagram: one reception question through the LangGraph StateGraph (solid = call, dashed = return)", fontsize=12)
fig.tight_layout()
fig.savefig(HERE / "sequence_diagram.png", dpi=160)
fig.savefig(HERE / "sequence_diagram.svg")
