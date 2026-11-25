# Hospital Reception Assistant: task order and dependencies

| # | Priority | Task | Role | Waits for | Due |
|---|---|---|---|---|---|
| 1 | P0 urgent | Create team GitHub repo, push prototype, add everyone | R3 | none | Day 2 |
| 2 | P0 urgent | Everyone runs the project on their laptop (Step 0) | All | #1 | Day 3 |
| 3 | P1 | Architecture + UML component diagram + agents table | R3 | #2 | Wk 11 |
| 4 | P1 | ER data model + Patient Lookup workflow diagram | R1 | #2 | Wk 11 |
| 5 | P1 | Source list (SOURCES.md) + RAG design diagram | R2 | #2 | Wk 11 |
| 6 | P1 | Reflection workflow diagram + metric definitions | R4 | #2 | Wk 11 |
| 7 | P1 | UML sequence diagram (same names as #3) | R5 | #3 | Wk 11 |
| 8 | P1 | Report template + meeting log started | R5 | none | Wk 11 |
| 9 | P1 | Design review package | R5 | #3 #4 #5 #6 #7 | Wk 11 |
| 10 | P2 | Final patient data + lookup tests + demo patient list | R1 | #2 | Wk 12 |
| 11 | P2 | Check/add documents, re-ingest, write 12-15 test Qs with expected doc_id | R2 | #2 | Wk 12 |
| 12 | P2 | Test LLM mode, fix crew.py, improve Planner routing | R3 | #2 | Wk 12 |
| 13 | P2 | Move Reflection to reflection.py | R4 | #12 (R3 OK on agents.py) | Wk 12 |
| 14 | P2 | Grow test set to 25-30, Hit Rate@5, 3 bad-draft tests | R4 | #10 #11 | Wk 12 |
| 15 | P2 | Polish app.py + db.py, log data model | R5 | #13 (score names fixed) | Wk 12 |
| 16 | P2 | Merge all branches, cli.py + evaluate.py pass | R3 | #10 #11 #13 #15 | Wk 12 |
| 17 | P3 | Code freeze + submission zip | R3 | #16 | Wk 13 (-5 days) |
| 18 | P3 | Final evaluation run, share eval_results.txt | R4 | #17 | Wk 13 |
| 19 | P3 | Each person sends own report section to R5 | All | #18 (for numbers) | Wk 13 (-5 days) |
| 20 | P3 | Assemble final PDF report + 8 slides | R5 | #18 #19 | Wk 13 |
| 21 | P3 | Peer evaluation form | All | none | Wk 13 |
| 22 | P4 | Demo rehearsal (R3 runs, R1 lookup, R4 reflection, R5 UI) | All | #20 | Wk 14 |

Who waits on whom (short):
- Everyone waits for R3's repo (#1) first.
- R5 waits for R3's architecture names before the sequence diagram, and for all diagrams before the design review.
- R4 waits for R1 (demo patients) and R2 (documents + expected doc_id) before the full test set.
- R3 waits for R1, R2, R4, R5 branches to integrate; then R4 runs final numbers; then R5 builds the report and slides.
