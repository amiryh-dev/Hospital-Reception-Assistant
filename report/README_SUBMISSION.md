# COMP 248 Team Project: Hospital Reception Assistant (Field: Health)
Section #__ · Team #__   (replace the # in the zip name and here)

| Folder | Contents |
|---|---|
| `report/COMP248_Final_Report.pdf` | Final report: rationale, research, design (architecture, agents + LLM choice, routing, RAG, reflection, data model, workflows, UML component + sequence, trade-offs, responsible AI), evaluation, individual sections, conclusion, assumptions, references, meeting log, results |
| `slides/` | 8-slide presentation (.pptx) with speaker notes |
| `code/hospital-assistant/` | Python prototype (no notebooks). Start with its README.md; free online deploy: DEPLOY.md |
| `code/hospital-assistant/docs/diagrams/` | All diagrams as PNG + SVG + source (.dot / .py / .mmd) |
| `code/hospital-assistant/docs/design/` | Agents table with LLM justification, metric definitions |
| `code/hospital-assistant/docs/SOURCES.md` | Knowledge base sources |
| `code/hospital-assistant/outputs/` | eval_results.txt, sample_transcript.txt, UI screenshots |

All patient data is synthetic. LLM mode uses the Groq API (free tier). No API keys are included; put your own `GROQ_API_KEY`
in `.env` (see `.env.example`) or, on Streamlit Community Cloud, in the app's Secrets. Without a key everything runs offline.
