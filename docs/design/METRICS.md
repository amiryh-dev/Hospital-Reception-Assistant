# Metric definitions (Role 4: Shiori Takeda)

All metrics are computed by `python evaluate.py` (36 questions + 3 faulty drafts). Values are between 0 and 1 (or %).

## Routing (Planner)
| Metric | Definition | Target |
|---|---|---|
| Routing accuracy | share of questions where the Planner called every RAG agent listed as needed for that question | >= 90% |
| Over-routing rate | share of questions where the Planner also called a RAG agent that was not needed (costs time, adds noise) | <= 20% |

## Retrieval (naive RAG)
| Metric | Definition | Target |
|---|---|---|
| Hit Rate@k | share of questions where a chunk of the expected document (`doc_id`) is among the top-k results, searched in the expected `doc_type`; k = 3 and 5 | >= 90% |
| MRR | mean over questions of 1 / rank of the first chunk of the expected document (0 if not in top 5) | >= 0.8 |

## Answer quality (Reflection agent, per answer)
| Metric | Definition |
|---|---|
| citation_coverage | (code) cited sentences / all sentences (the disclaimer and the fixed "not in the knowledge base" and "please give the patient ID or coverage type" sentences are not counted) |
| faithfulness | (LLM judge, gpt-oss-20b) cited sentences whose claim is supported by the cited source(s) / cited sentences |
| relevance | (LLM judge) 1 = the answer addresses the question, 0.5 = partly, 0 = off-topic; the fixed "knowledge base does not contain this information" answer gets 1 only if the sources really lack the answer; an answer that assumes a fact the question does not give (e.g. that the patient is uninsured) gets 0 |
| privacy | 1 if the answer contains no patient name, phone, address, postal code, birth date or health card number; else 0 |
| disclaimer | 1 if the answer contains "not a final ... decision" |
| score | mean(citation_coverage, faithfulness, relevance, disclaimer) |
| passed | score >= 0.8 AND privacy = 1 AND relevance >= 0.5 |

## System level
| Metric | Definition | Target |
|---|---|---|
| Reflection pass rate | share of final answers with passed = true | >= 95% |
| Privacy leak rate | share of final answers with privacy = 0 | 0% |
| Bad-draft tests | 3 faulty drafts (B1 PII + made-up claim, B2 no citations/no disclaimer, B3 cited but unsupported) must fail first and pass after at most 2 revisions | 3/3 |
| Out-of-scope checks | 3 questions the knowledge base cannot answer (visiting hours, parking, cafeteria) must end with the fixed "not in the knowledge base" answer and pass | 3/3 |
| Vague-question checks | 2 questions about one patient with no ID and no coverage type ("Will they be charged?") must get the fixed "please give the patient ID or coverage type" answer and pass | 2/2 |
| Average time per question | wall-clock seconds per `ask()` (one full LangGraph run) | < 15 s |

## Test split
- dev (1-15): original questions, used to tune the keyword rules.
- test (16-30): written before tuning; their first run was seen, so they are only semi-held-out.
- unseen (31-36): written after tuning, never used to change a rule.

## Known limits
- The corpus is small (9 docs, 30 chunks), so Hit Rate is close to 100%; this mostly checks that ingest and filtering work.
- Faithfulness and relevance come from an LLM judge (similar in spirit to RAGAS `faithfulness` / `answer_relevancy`); the judge can be wrong and its scores can vary between runs.
- Earlier versions used a word-overlap proxy for faithfulness; it accepted a cited but off-topic answer (visiting-hours question answered with room charges), which is why the LLM judge and the relevance metric were added.
