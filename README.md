# Hospital Reception Assistant (COMP 248 project, health field)

A multi-agent assistant for a hospital registration desk in Ontario. It answers reception questions about
OHIP / UHIP / IFHP coverage, hospital policies and one patient's coverage status. Every answer has
citations and is checked by a Reflection agent before it is shown. **All patient data is synthetic (Faker).**

Built with **LangGraph** (the 5 agents are nodes of a `StateGraph` with conditional routing and a reflection
retry loop, `graph.py`), **LangChain** (Groq chat model `langchain-groq`, tools, Chroma vector store
`langchain-chroma`), **ChromaDB** (RAG) and **Streamlit** (UI).

**Online only:** the system needs internet and a free Groq API key (`GROQ_API_KEY`). There is no offline/rule-based mode.

## Run it (about 3 minutes)
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt     # + "pip install pytest" for the tests
cp .env.example .env               # then write your free key from console.groq.com: GROQ_API_KEY=gsk_...
python data/generate_patients.py   # 150 synthetic patients -> data/hospital.db (SQLite)
python ingest.py                   # 9 documents -> 30 chunks in ChromaDB (chroma_db/)
python cli.py                      # 5 sample questions in the terminal
python evaluate.py                 # 36 questions + 3 bad drafts + 3 extra + 3 out-of-scope + 2 vague-question checks -> outputs/eval_results.txt
python -m pytest -q tests          # 23 smoke tests (use a fake LLM, so no key or internet needed)
streamlit run app.py               # web UI at http://localhost:8501
python graph.py                    # prints the LangGraph graph (Mermaid) -> docs/diagrams/langgraph_flow.mmd
```
`app.py` also builds `data/hospital.db` and the ChromaDB index by itself if they are missing, so a fresh
server (Streamlit Community Cloud) needs no setup step. Deploying online for free: see `DEPLOY.md`.
The first ChromaDB run downloads its small embedding model (all-MiniLM-L6-v2, about 80 MB).

## How each agent uses the LLM (Groq API, online only)
| Step | What the LLM does | Code checks around it |
|---|---|---|
| Planner routing | `openai/gpt-oss-20b` returns a JSON plan | merged with keyword rules (an agent is called if the LLM OR the rules ask); only a patient ID that is in the question is used; a vague question about one patient (no ID, no coverage type) gets a fixed "please give the patient ID or coverage type" answer instead of a guess |
| Patient Lookup | `openai/gpt-oss-20b` makes the `patient_lookup_tool` call (LangChain `bind_tools`) | the ID must match the question; the SQL query is fixed and read-only |
| Answer writing | `openai/gpt-oss-120b` writes 3-6 cited sentences, or the fixed "not in the knowledge base" sentence | unknown patient ID: fixed answer without LLM |
| Reflection | `openai/gpt-oss-20b` judges relevance and semantic support of every cited sentence | citations, privacy (PII) and disclaimer are checked by code |
| Reflection rewrite | `openai/gpt-oss-20b` rewrites the draft with the feedback (max 2) | PII is masked by code before the draft goes back to the LLM |

If a Groq call fails (wrong key, no internet, rate limit), the run stops and the page shows the error; no answer
is given without the LLM.
All LLM calls go through LangChain (`ChatGroq` in `llm.py`). The CrewAI side version (`crew.py`) of earlier
versions was removed: the course requires LangChain + LangGraph, and one code path is easier to keep correct.

## Architecture (5 agents, two levels)
| Level | Agent | Tool | LLM | Why this LLM |
|---|---|---|---|---|
| 1 | Planner / Router | none (routes with LangGraph conditional edges) | gpt-oss-120b to write, gpt-oss-20b to route (Groq) | writing a cited, safe answer needs the strongest reasoning; routing is a small JSON task |
| 2 | Patient Lookup | LangChain tool `patient_lookup_tool` (read-only SQL) | gpt-oss-20b makes the tool call | the LLM only chooses the tool argument; the query itself is fixed and parameterised, safer than letting an LLM write SQL |
| 2 | Insurance RAG | LangChain tool `insurance_search_tool` (Chroma vector store, `doc_type=insurance`) | none | retrieval is done by embeddings (all-MiniLM-L6-v2); a chat LLM adds cost and no accuracy |
| 2 | Policy RAG | LangChain tool `policy_search_tool` (Chroma vector store, `doc_type=policy`) | none | same as Insurance RAG |
| 2 | Reflection | code checks + rewrite | gpt-oss-20b for the rewrite | checks are deterministic code (repeatable); the rewrite is short |

Full table with inputs/outputs: `docs/design/AGENTS.md`. Diagrams: `docs/diagrams/`.

LangGraph flow (`graph.py`): `planner` → conditional edge → `patient_lookup` (if a patient ID) and/or
`insurance_rag` / `policy_rag` (run in parallel when both are needed) → `writer` (Planner writes the answer with
`[n]` / `[DB]` citations) → `reflection` → conditional edge: passed or 2 rewrites done → END, else `revise` →
back to `reflection`. The UI (front-desk console) shows the patient card from the SQL tool, quick-question buttons, a "What ran" strip of the LangGraph nodes, the cited answer with Sources / Rejected drafts tabs, the Reflection gauges (code vs LLM judge) and the full trace; each answer is logged in `data/logs.db`.

## Files
| File | What it does | Owner |
|---|---|---|
| `data/generate_patients.py` | 150 synthetic Ontario patients (Faker, seed 248) | Role 1 (Nayla Bambrah) |
| `tools.py` | LangChain tools: read-only SQL lookup, ChromaDB search (LangChain Chroma store), PII list for Reflection | Role 1 (Nayla Bambrah) + Role 2 (Kush Shashikantbhai Patel) |
| `docs/insurance/*.md`, `docs/policies/*.md`, `ingest.py` | knowledge base + ChromaDB ingest | Role 2 (Kush Shashikantbhai Patel) |
| `agents.py`, `graph.py`, `llm.py`, `text_utils.py` | Planner and worker agents, LangGraph StateGraph, LangChain Groq model | Role 3 (Amirhossein Younesi Heravi) |
| `reflection.py`, `evaluate.py`, `tests/` | Reflection agent, evaluation, smoke tests | Role 4 (Shiori Takeda) |
| `app.py`, `cli.py`, `db.py` | Streamlit UI, CLI, query log | Role 5 (Wub Gebreyohannes) |

## Data model
- **SQLite `hospital.db`**: `patient(patient_id PK, first_name, last_name, birth_date, sex, phone, address, city,
  postal_code, language)`, `coverage(patient_id FK, coverage_type, health_card_number, card_expiry, insurer,
  resident_since)`, `encounter(encounter_id PK, patient_id FK, visit_date, department, reason)`.
- **SQLite `logs.db`**: `query_log(id, asked_at, question, plan, agents, answer, reflection_score, privacy, passed, revisions)`.
- **ChromaDB `hospital_docs`**: one chunk per document section; metadata `doc_id, title, section, doc_type, source`.
ER diagram: `docs/diagrams/er_data_model.png`.

## Evaluation (`python evaluate.py`)
36 questions with expected agents and expected document (dev 1-15, test 16-30, unseen 31-36), plus 3
faulty drafts that must fail first and pass after revision. Metrics: routing accuracy, over-routing rate,
Hit Rate@3/@5, MRR, Reflection pass rate, citation coverage, faithfulness, privacy-leak rate. Definitions in
`docs/design/METRICS.md`. Results of the latest online run (Groq): `outputs/eval_results.txt`.

## Responsible AI
- **Privacy (PHIPA):** synthetic data only; the lookup tool returns minimum fields; Reflection blocks any
  name, phone, address, postal code, birth date or card number; requests for personal details are
  answered with the privacy policy.
- **Explainability:** every sentence has a citation, sources are shown, the agent trace and scores are visible.
- **Fairness:** the same rules apply to every coverage type; the answer never denies emergency care.
- **Safety:** every answer ends with "guidance, not a final billing or medical decision".
- **Security:** keys only in `.env` or Streamlit Secrets (both git-ignored); the LLM never writes SQL; the database is opened read-only.

## Troubleshooting
| Problem | Fix |
|---|---|
| `pip install chromadb` fails on Windows | install "Microsoft C++ Build Tools", or use Python 3.11/3.12 (not the newest preview) |
| `sqlite3` version error from chromadb | `pip install pysqlite3-binary`, or use Python 3.11+ from python.org |
| `Collection hospital_docs does not exist` | run `python ingest.py` from the project folder |
| `no such table: coverage` | run `python data/generate_patients.py` |
| First run hangs at "onnx.tar.gz" | it downloads the embedding model once (80 MB); wait or check the internet |
| Red error "GROQ_API_KEY is missing" | put the key in `.env` (or Streamlit Secrets) and restart Streamlit |
| `LLMError: AuthenticationError` | the Groq key is wrong |
| `LLMError: ... RateLimitError` | Groq free-tier limit reached; wait a minute and ask again |
| `[llm] ... NotFoundError` for the model | set `HRA_PLANNER_MODEL` / `HRA_WORKER_MODEL` in `.env` to a current Groq production model (console.groq.com/docs/models) |
| `ModuleNotFoundError: langgraph` / `langchain_groq` | `pip install -r requirements.txt` again (LangGraph and LangChain packages were added) |
| `[llm] tool call failed` | the model did not return a tool call; the Patient Lookup agent calls the tool directly instead |
| Port 8501 busy | `streamlit run app.py --server.port 8502` |

## Limitations / assumptions
- Insurance documents are simplified summaries of ontario.ca, uhip.ca and canada.ca pages; hospital policies
  are written by the team for a fictional "Toronto General Demo Hospital". See `docs/SOURCES.md`.
- The knowledge base is small (9 documents, 30 chunks), so retrieval metrics are near 100%; a larger corpus
  would give a more realistic score.
- The keyword safety net of the Planner was tuned on questions 1-30; the dev/test/unseen split in `evaluate.py` shows how much is tuned.
- Faithfulness and relevance come from an LLM judge (gpt-oss-20b), which can itself make mistakes; privacy, citations and the disclaimer are checked by code.
- The system needs internet and the Groq API; there is no offline fallback.
- `outputs/eval_results.txt` is an LLM-mode (Groq) run of the previous orchestrator: routing 36/36 after merging the LLM plan with the keyword rules (the LLM alone: 29/36). LLM outputs can vary between runs. The LangGraph version has the same prompts, models and logic, but its online numbers have not been measured yet.
