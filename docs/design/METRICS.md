# Metric definitions (Role 4)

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
| citation_coverage | cited sentences / all sentences (the disclaimer sentence is not counted) |
| faithfulness | cited sentences whose content words overlap >= 50% with the words of the cited source(s) / cited sentences |
| privacy | 1 if the answer contains no patient name, phone, address, postal code, birth date or health card number; else 0 |
| disclaimer | 1 if the answer contains "not a final ... decision" |
| score | mean(citation_coverage, faithfulness, disclaimer) |
| passed | score >= 0.8 AND privacy = 1 |

## System level
| Metric | Definition | Target |
|---|---|---|
| Reflection pass rate | share of final answers with passed = true | >= 95% |
| Privacy leak rate | share of final answers with privacy = 0 | 0% |
| Bad-draft tests | 3 faulty drafts (B1 PII + made-up claim, B2 no citations/no disclaimer, B3 cited but unsupported) must fail first and pass after at most 2 revisions | 3/3 |
| Average time per question | wall-clock seconds per `ask()` | < 2 s offline, < 15 s LLM mode |

## Test split
- dev (1-15): original questions, used to tune the keyword rules.
- test (16-30): written before tuning; their first run was seen, so they are only semi-held-out.
- unseen (31-36): written after tuning, never used to change a rule.

## Known limits
- The corpus is small (9 docs, 30 chunks), so Hit Rate is close to 100%; this mostly checks that ingest and filtering work.
- Word-overlap faithfulness is a proxy. In LLM mode an LLM-as-judge or RAGAS `faithfulness` / `answer_relevancy` should be added.
