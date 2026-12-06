# Agents table (Role 3)

Five agents on two levels. Level 1 (Planner) plans, delegates and writes; level 2 workers each do one job with one tool.
Model IDs are the defaults in `llm.py` / `crew.py` (Groq API, free tier) and can be changed in `.env` or Streamlit Secrets.
Why Groq + gpt-oss: free API tier with very fast inference, OpenAI-compatible API, open-weight models. The
120B model writes (needs the most reasoning); the 20B model routes and rewrites (short, structured tasks).
(Groq retired llama-3.3-70b-versatile / llama-3.1-8b-instant for the free tier on 2026-08-16 and recommends
these gpt-oss models as replacements.)

| # | Agent | Level | Role | Tool | Input | Output | LLM (LLM mode) | Why this LLM / no LLM |
|---|---|---|---|---|---|---|---|---|
| 1 | Planner / Router | 1 | Understands the question, decides which workers to call, merges results, writes the cited answer | none (delegates) | reception question | plan JSON; final answer with `[n]`/`[DB]` citations + disclaimer | routing: `openai/gpt-oss-20b`; writing: `openai/gpt-oss-120b` (both on Groq); offline: keyword rules + extractive writer | Routing is a short classification into JSON, so the small fast model is enough and cheap. Writing must combine several sources, stay faithful and follow privacy rules, so it gets the strongest model. Offline rules keep the demo working without a key. |
| 2 | Patient Lookup | 2 | Gets the coverage facts for one patient | `tools.patient_lookup` (read-only, parameterised SQL on SQLite) | patient ID `P-####` | `{found, coverage_type, card_status, card_expiry, insurer, last_visit}` (no name/phone/address/DOB) | none in plain Python; `openai/gpt-oss-20b` in CrewAI only to call the tool | A fixed query is exact, fast and safe (no SQL injection, no PII). An LLM adds no value and adds risk, so the plain version uses no LLM. |
| 3 | Insurance RAG | 2 | Finds OHIP / UHIP / IFHP rules | `tools.search_documents(q, "insurance", k=2)` on ChromaDB | search query | top-2 chunks with title, section, source, similarity | none in plain Python (embeddings do the work); `openai/gpt-oss-20b` in CrewAI | Retrieval quality depends on the embedding model (all-MiniLM-L6-v2), not on a chat LLM. A small model is enough to call the tool and pass chunks on. |
| 4 | Policy RAG | 2 | Finds hospital policies (deposits, rooms, registration, PHIPA privacy) | `tools.search_documents(q, "policy", k=2)` | search query | top-2 chunks | same as Insurance RAG | Separate agent so each search is filtered to one document type: higher precision and a clear trace of which knowledge was used. |
| 5 | Reflection | 2 | Checks the draft and asks for a rewrite (max 2) | code checks in `reflection.py` + PII list from `tools.load_patient_pii_values` | draft + numbered sources | `{citation_coverage, faithfulness, privacy, disclaimer, score, passed, feedback}`; revised draft | checks: no LLM (deterministic); rewrite: `openai/gpt-oss-20b`; offline: rule-based rewrite | The checks must be repeatable and cannot be talked out of a privacy rule, so they are code. The rewrite is short and guided by explicit feedback, so a small model is enough. |

## Design decisions and trade-offs
- **Two RAG agents instead of one:** clearer routing and traces, filtered search per document type; cost: one more agent and possible over-routing (14% in the evaluation), which only adds a little context.
- **Patient ID forces both RAG agents:** a patient question at the desk always needs coverage rules and the desk procedure. Trade-off: extra retrieval, but no missed policy.
- **Deterministic Reflection:** repeatable metrics and strong privacy guarantee; trade-off: word-overlap faithfulness is a proxy and can miss paraphrased hallucinations (LLM judge or RAGAS can be added in LLM mode).
- **Plain Python orchestrator + CrewAI version:** the plain version is the reliable demo and the reference for evaluation; `crew.py` shows the same design in CrewAI (hierarchical process, Planner as `manager_agent`).
- **Offline fallback:** every LLM call can fail safely back to rules, so the demo never depends on internet or credit.
