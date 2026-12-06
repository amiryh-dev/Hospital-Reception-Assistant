# Hospital Reception Assistant (COMP 248 project, health field)

A multi-agent assistant for a hospital registration desk in Ontario. It answers reception questions about
OHIP / UHIP / IFHP coverage, hospital policies and one patient's coverage status. Every answer has
citations and is checked by a Reflection agent before it is shown. **All patient data is synthetic (Faker).**

## Run it (about 3 minutes)
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt     # + "pip install pytest" for the tests
python data/generate_patients.py   # 150 synthetic patients -> data/hospital.db (SQLite)
python ingest.py                   # 9 documents -> 30 chunks in ChromaDB (chroma_db/)
python cli.py                      # 5 sample questions in the terminal
python evaluate.py                 # 36 test questions + 3 bad-draft tests -> outputs/eval_results.txt
python -m pytest -q tests          # 6 smoke tests (offline)
streamlit run app.py               # web UI at http://localhost:8501
pip install -r requirements-crewai.txt && python crew.py --check   # optional CrewAI version (no LLM call)
```
`app.py` also builds `data/hospital.db` and the ChromaDB index by itself if they are missing, so a fresh
server (Streamlit Community Cloud) needs no setup step. Deploying online for free: see `DEPLOY.md`.
The first ChromaDB run downloads its small embedding model (all-MiniLM-L6-v2, about 80 MB).

## Two modes
| | LLM mode (use this for the demo) | Offline mode (always works) |
|---|---|---|
| How to turn on | free key from console.groq.com: `cp .env.example .env` and put `GROQ_API_KEY` in `.env` (or Streamlit Secrets) | no key, or `HRA_OFFLINE=1` |
| Planner routing | LLM returns a JSON plan (`openai/gpt-oss-20b` on Groq) | keyword rules |
| Answer writing | LLM writes 3-6 cited sentences (`openai/gpt-oss-120b` on Groq) | extractive: best sentences from the top chunks |
| Reflection rewrite | LLM rewrites the draft (`openai/gpt-oss-20b` on Groq) | removes unsupported/uncited sentences, masks PII |
| Reflection checks | same code checks in both modes | same |

If an LLM call fails (wrong key, no internet), the agent falls back to the rules and the Streamlit page shows
a warning. The Streamlit sidebar has a switch to force offline mode for a side-by-side comparison.
`crew.py` is the same design built with **CrewAI** (hierarchical process, Planner as manager agent).

## Architecture (5 agents, two levels)
| Level | Agent | Tool | LLM (LLM mode) | Why this LLM |
|---|---|---|---|---|
| 1 | Planner / Router | none (delegates) | gpt-oss-120b to write, gpt-oss-20b to route (Groq) | writing a cited, safe answer needs the strongest reasoning; routing is a small JSON task |
| 2 | Patient Lookup | read-only SQL (`tools.patient_lookup`) | none needed (fixed query) | a parameterised query is safer and cheaper than letting an LLM write SQL |
| 2 | Insurance RAG | ChromaDB search, `doc_type=insurance` | none in plain version; gpt-oss-20b in CrewAI | retrieval is done by embeddings; a small model is enough to call the tool |
| 2 | Policy RAG | ChromaDB search, `doc_type=policy` | none in plain version; gpt-oss-20b in CrewAI | same as Insurance RAG |
| 2 | Reflection | code checks + rewrite | gpt-oss-20b for the rewrite | checks are deterministic code (repeatable); the rewrite is short |

Full table with inputs/outputs: `docs/design/AGENTS.md`. Diagrams: `docs/diagrams/`.

Flow: question → Planner plan → (Patient Lookup) + (Insurance RAG) + (Policy RAG) → Planner writes the
answer with `[n]` / `[DB]` citations → Reflection scores it → if score < 0.8 or a privacy leak, rewrite
(max 2) → UI shows answer, sources, scores and the agent trace → logged in `data/logs.db`.

## Files
| File | What it does | Owner |
|---|---|---|
| `data/generate_patients.py` | 150 synthetic Ontario patients (Faker, seed 248) | Role 1 |
| `tools.py` | read-only SQL lookup tool, ChromaDB search tool, PII list for Reflection | Role 1 + 2 |
| `docs/insurance/*.md`, `docs/policies/*.md`, `ingest.py` | knowledge base + ChromaDB ingest | Role 2 |
| `agents.py`, `llm.py`, `crew.py`, `text_utils.py` | Planner, workers, orchestration, CrewAI version | Role 3 |
| `reflection.py`, `evaluate.py`, `tests/` | Reflection agent, evaluation, smoke tests | Role 4 |
| `app.py`, `cli.py`, `db.py` | Streamlit UI, CLI, query log | Role 5 |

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
`docs/design/METRICS.md`. Latest offline results: `outputs/eval_results.txt`.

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
| App says "offline mode" although you have a key | check `.env` is in the project folder and `HRA_OFFLINE` is not `1`; restart Streamlit |
| `[llm] falling back to rules: AuthenticationError` | the Groq key is wrong; offline mode still works |
| `[llm] ... RateLimitError` | Groq free-tier limit reached; wait a minute (offline rules answer meanwhile) |
| `[llm] ... NotFoundError` for the model | set `HRA_PLANNER_MODEL` / `HRA_WORKER_MODEL` in `.env` to a current Groq production model (console.groq.com/docs/models) |
| CrewAI: "LLM provider not found" | `pip install -r requirements-crewai.txt`; model strings must look like `groq/openai/gpt-oss-20b` |
| CrewAI: manager agent error | the manager (Planner) must not have tools and must not be in the `agents` list (already so in `crew.py`) |
| Port 8501 busy | `streamlit run app.py --server.port 8502` |

## Limitations / assumptions
- Insurance documents are simplified summaries of ontario.ca, uhip.ca and canada.ca pages; hospital policies
  are written by the team for a fictional "Toronto General Demo Hospital". See `docs/SOURCES.md`.
- The knowledge base is small (9 documents, 30 chunks), so retrieval metrics are near 100%; a larger corpus
  would give a more realistic score.
- Offline routing is keyword based; the dev/test/unseen split in `evaluate.py` shows how much is tuned.
- The offline faithfulness score is a word-overlap proxy; RAGAS-style LLM judging can be added in LLM mode.
- LLM mode (Groq) and the live CrewAI run have not yet been tested with a real API key; offline mode is fully tested.
