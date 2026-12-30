# Deploy AI Ambulance Dispatcher on Streamlit Community Cloud

> **Simulation for learning. Not for real emergencies.**

Everything inside `ai_ambulance/` is already configured for **Streamlit Community Cloud**:
- `requirements.txt` — pinned dependencies (`streamlit`, `plotly`, `networkx`, `pandas`, `scikit-learn`, `python-dotenv`, `google-genai`, `pytest`)
- `.streamlit/config.toml` — dark glass-matched theme & server settings
- `.streamlit/secrets.toml.example` — optional Gemini API key template (secrets stay out of Git)
- `.gitignore` — ignores `.venv/`, `.env`, `.streamlit/secrets.toml`, and caches

---

## Step-by-Step Deployment (about 3 minutes)

### 1. Push `ai_ambulance/` to a GitHub repository
Open PowerShell inside the `ai_ambulance` folder:

```powershell
cd "c:\Users\Sivadurga prasad\OneDrive\Desktop\Artificial Intelligence\term project\ai_ambulance"
git init
git add .
git commit -m "Initial commit: AI Ambulance Dispatcher"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo-name>.git
git push -u origin main
```

*(Never commit `.env` or `.streamlit/secrets.toml` — `.gitignore` already excludes both.)*

### 2. Deploy on Streamlit Community Cloud
1. Go to https://share.streamlit.io and sign in with your GitHub account.
2. Click **Create app** → **Yup, I have an app**.
3. Select your repository (`<your-username>/<your-repo-name>`) and branch (`main`).
4. Set **Main file path** to:
   - `app.py` *(if you pushed the contents of `ai_ambulance/` as the repo root)*
   - OR `ai_ambulance/app.py` *(if you pushed the parent `term project/` folder)*
5. Click **Advanced settings** → choose **Python 3.14** (matching your tested environment) and click **Save**.
6. *(Optional)* Only if you want free-text LLM symptom parsing online, open **Secrets** and paste:
   ```toml
   GEMINI_API_KEY = "your_real_key_here"
   GEMINI_MODEL = "gemini-2.5-flash"
   ```
   *(Skip this to run 100% offline with the symptom checklist.)*
7. Click **Deploy!**

Within 1–2 minutes, Streamlit Community Cloud will give you a public live link like:
`https://<your-app-name>.streamlit.app`
