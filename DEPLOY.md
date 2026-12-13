# Deploy for free on Streamlit Community Cloud

## Steps
1. **Get a free Groq key:** sign in at https://console.groq.com/keys and create an API key (starts with `gsk_`).
   Keep it private. Never put it in a file that goes to GitHub.
2. **Push the code to a public GitHub repository.** The simplest layout is this `hospital-assistant` folder as the
   repository root (so `app.py` and `requirements.txt` are at the top). Check that `.env` and
   `.streamlit/secrets.toml` are NOT in the repo (`.gitignore` already excludes them).
3. **Create the app:** go to https://share.streamlit.io, sign in with GitHub, click **Create app** →
   *Deploy a public app from GitHub*, pick the repository and branch `main`, and set **Main file path** to `app.py`
   (or `code/hospital-assistant/app.py` if you pushed the whole submission folder).
   In **Advanced settings** choose Python **3.12**.
4. **Add the key in Secrets** (Advanced settings, or later App → Settings → Secrets), one line:
   ```toml
   GROQ_API_KEY = "gsk_your_key_here"
   ```
   See `.streamlit/secrets.toml.example`. The key is required: the app works online only.
5. **Deploy.** The first start installs `requirements.txt` and downloads the small embedding model (about 80 MB),
   so it takes a few minutes. If `data/hospital.db` or the ChromaDB index is missing or made by another chromadb
   version, the app rebuilds them by itself.
6. Share the `*.streamlit.app` link. The header shows "Online · Groq" when the key is set; if a Groq call fails, the page
   shows a red error and no answer.

Notes: the free tier sleeps after some days without visits (click "wake up"). Groq's free tier has rate limits;
when they are hit, the page shows an error; wait a minute and ask again. `requirements.txt` includes LangGraph and
the LangChain packages (`langchain-core`, `langchain-groq`, `langchain-chroma`), so redeploy ("Reboot app") after updating.
