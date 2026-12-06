# Diagrams
Each diagram has its source (`.dot` Graphviz, or `.py` / `.mmd` for the sequence diagram) and rendered `.png` + `.svg`.
Re-render: `for f in *.dot; do dot -Tpng -Gdpi=160 $f -o ${f%.dot}.png; dot -Tsvg $f -o ${f%.dot}.svg; done`
and `python sequence_diagram.py`. GitHub renders `sequence_diagram.mmd` directly.

| File | Shows | Owner |
|---|---|---|
| architecture | 2-level, 5-agent architecture with data stores and LLM API | Role 3 |
| uml_component | UML components and the interfaces between them | Role 3 |
| planner_workflow | Planner/Router routing workflow (LLM or rules) | Role 3 |
| patient_lookup_workflow | Tool-using Patient Lookup agent | Role 1 |
| er_data_model | SQLite tables, ChromaDB chunk, log table, tool output | Role 1 |
| rag_design | Naive RAG: ingest + query path | Role 2 |
| reflection_workflow | Reflection metrics and rewrite loop | Role 4 |
| sequence_diagram | UML sequence diagram of one question (same names as above) | Role 5 |
