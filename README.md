# China+1 Sourcing Intelligence

The Streamlit dashboard uses a controlled Neon serving release to compare non-China sourcing candidates. It includes product exposure, country comparisons, weighted diversification scenarios, and the evidence behind the forecast cutoff. Each view explains its charts, metrics, and controls. The floating chat button opens a Gemini and LangGraph conversation about the selected market.

## Run locally

```shell
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

## Deploy on Streamlit Community Cloud

Sign in to Streamlit Community Cloud with the GitHub account that can administer this repository. Select the `main` branch and `streamlit_app.py` as the entry point. Add the read-only Neon `DATABASE_URL` and the project's `GEMINI_API_KEY` in the app's Secrets settings. The repository contains the application and theme. Database credentials and published predictions are deployed separately. [Streamlit Community Cloud sign-in](https://share.streamlit.io/) · [Secrets settings](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management)

For a demonstration, select **United States**, product **`640391`**, and the **August 2026 forecast**. Compare Viet Nam and Cambodia or try an equal five-percentage-point shift from China in the Scenario lab. The inputs and forecast limitations appear within the dashboard.
