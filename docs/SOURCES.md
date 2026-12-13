# Knowledge base sources (Role 2: Kush Shashikantbhai Patel)

The RAG knowledge base has 9 Markdown documents (30 chunks) in `docs/insurance/` and `docs/policies/`.
Insurance documents are simplified, student-written summaries of public government pages (real field-specific
sources). Hospital policies are written by the team for a fictional "Toronto General Demo Hospital", because real
hospital internal policies are not public. **Check the official pages before any real use.**

| doc_id | Type | File | Based on (official source) |
|---|---|---|---|
| ohip_eligibility | insurance | docs/insurance/ohip_eligibility.md | ontario.ca, "Apply for OHIP and get a health card" — https://www.ontario.ca/page/apply-ohip-and-get-health-card |
| health_card_validity | insurance | docs/insurance/health_card_validity.md | ontario.ca, "Renew or replace your health card" — https://www.ontario.ca/page/health-cards |
| uninsured_services | insurance | docs/insurance/uninsured_services.md | Health Insurance Act, R.R.O. 1990, Reg. 552 — https://www.ontario.ca/laws/regulation/900552 ; ontario.ca "What OHIP covers" — https://www.ontario.ca/page/what-ohip-covers |
| uhip_ifhp | insurance | docs/insurance/uhip_ifhp.md | UHIP — https://uhip.ca ; Interim Federal Health Program (IRCC) — https://www.canada.ca/en/immigration-refugees-citizenship/services/refugees/help-within-canada/health-care/interim-federal-health-program.html |
| registration_documents | policy | docs/policies/registration_documents.md | team-written sample policy |
| expired_card | policy | docs/policies/expired_card.md | team-written sample policy (uses the OHIP card-validation idea above) |
| uninsured_charges | policy | docs/policies/uninsured_charges.md | team-written sample policy |
| room_upgrade | policy | docs/policies/room_upgrade.md | team-written sample policy, consistent with Reg. 552 preferred accommodation |
| privacy_requests | policy | docs/policies/privacy_requests.md | based on Personal Health Information Protection Act, 2004 (PHIPA) — https://www.ontario.ca/laws/statute/04p03 |

## Other technical sources
- ChromaDB documentation — https://docs.trychroma.com
- Sentence-Transformers all-MiniLM-L6-v2 (default ChromaDB embedding) — https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
- LangGraph documentation (StateGraph, conditional edges, loops) — https://langchain-ai.github.io/langgraph/
- LangChain documentation (tools, ChatGroq, Chroma vector store) — https://python.langchain.com/
- Groq API documentation (models, deprecations, OpenAI-compatible chat API) — https://console.groq.com/docs/models
- OpenAI gpt-oss open-weight models (gpt-oss-120b, gpt-oss-20b) — https://openai.com/index/introducing-gpt-oss/
- Streamlit Community Cloud (free deployment, secrets) — https://docs.streamlit.io/deploy/streamlit-community-cloud
- Streamlit documentation — https://docs.streamlit.io
- Faker (synthetic data) — https://faker.readthedocs.io
- Lewis et al. (2020), "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks", NeurIPS.
- Madaan et al. (2023), "Self-Refine: Iterative Refinement with Self-Feedback", NeurIPS.
- Es et al. (2024), "RAGAS: Automated Evaluation of Retrieval Augmented Generation", EACL demo.

Note: URLs were taken from the team's research notes; Role 2 (Kush Shashikantbhai Patel) should open each link once more before submission
to confirm it still works.
