# ScamEvo Streamlit Dashboard

This repo contains the Streamlit dashboard for **SCAM-EVO**.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Push this folder as a GitHub repo.
2. Go to Streamlit Community Cloud and create a new app.
3. Select your repo + branch.
4. Set the main file path to `app.py`.

If you later want this dashboard to call your deployed backend, add secrets/env vars in Streamlit Cloud (App settings -> Secrets) and call your API from within the app.
