# Deploy for free on Streamlit Community Cloud

## English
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
   See `.streamlit/secrets.toml.example`. Without a key the app still works in offline (rule-based) mode.
5. **Deploy.** The first start installs `requirements.txt` and downloads the small embedding model (about 80 MB),
   so it takes a few minutes. If `data/hospital.db` or the ChromaDB index is missing or made by another chromadb
   version, the app rebuilds them by itself.
6. Share the `*.streamlit.app` link. The sidebar shows "LLM mode" when the key works; if a Groq call fails, the page
   shows a yellow warning and answers with the offline rules.

Notes: the free tier sleeps after some days without visits (click "wake up"). Groq's free tier has rate limits;
when they are hit, the app falls back to offline rules for that question. `crew.py` (CrewAI) is not part of the
web app; its packages are in `requirements-crewai.txt` so they do not slow down the deploy.

## فارسی
۱. **کلید رایگان Groq بگیرید:** در https://console.groq.com/keys وارد شوید و یک API key بسازید (با `gsk_` شروع می‌شود).
   این کلید را هرگز داخل فایلی که به GitHub می‌رود نگذارید.
۲. **کد را در یک ریپازیتوری عمومی GitHub بگذارید.** ساده‌ترین حالت: همین پوشه‌ی `hospital-assistant` ریشه‌ی ریپو باشد
   (یعنی `app.py` و `requirements.txt` در بالاترین سطح). مطمئن شوید `.env` و `.streamlit/secrets.toml` داخل ریپو نیستند
   (`.gitignore` آن‌ها را کنار می‌گذارد).
۳. **ساخت اپ:** به https://share.streamlit.io بروید، با GitHub وارد شوید، **Create app** ← *Deploy a public app from GitHub*،
   ریپو و شاخه‌ی `main` را انتخاب کنید و **Main file path** را `app.py` بگذارید
   (اگر کل پوشه‌ی تحویل را push کرده‌اید: `code/hospital-assistant/app.py`). در **Advanced settings** نسخه‌ی Python را **3.12** بگذارید.
۴. **کلید را در Secrets بگذارید** (در Advanced settings، یا بعداً App ← Settings ← Secrets)، فقط یک خط:
   ```toml
   GROQ_API_KEY = "gsk_your_key_here"
   ```
   نمونه در `.streamlit/secrets.toml.example` است. بدون کلید هم اپ در حالت آفلاین (قانون‌محور) کار می‌کند.
۵. **Deploy را بزنید.** اولین اجرا چند دقیقه طول می‌کشد (نصب پکیج‌ها و دانلود مدل embedding حدود ۸۰ مگابایت).
   اگر `data/hospital.db` یا ایندکس ChromaDB نباشد یا با نسخه‌ی دیگری از chromadb ساخته شده باشد، اپ خودش دوباره می‌سازدشان.
۶. لینک `*.streamlit.app` را به اشتراک بگذارید. اگر کلید درست باشد نوار کناری «LLM mode» نشان می‌دهد؛ اگر تماس با Groq خطا بدهد،
   صفحه یک هشدار زرد نشان می‌دهد و با قوانین آفلاین جواب می‌دهد.

نکته: نسخه‌ی رایگان بعد از چند روز بدون بازدید به خواب می‌رود (دکمه‌ی wake up). Groq رایگان محدودیت تعداد درخواست دارد؛
در آن صورت همان سؤال با قوانین آفلاین جواب داده می‌شود. `crew.py` (نسخه‌ی CrewAI) جزو اپ وب نیست و پکیج‌هایش در
`requirements-crewai.txt` است.
