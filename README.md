# OpsLens — IT Ticket Routing Classifier

A Streamlit web app that classifies IT support ticket descriptions into four routing teams (**Application Support**, **Network Support**, **Database Support**, and **Access Support**) using a trained scikit-learn (`1.6.1`) TF-IDF + Logistic Regression pipeline.

## Run Locally

From the `Day7` folder:

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

## Deploy to Streamlit Community Cloud (Recommended)

1. Push the contents of `Day7/` to a GitHub repository (make sure `artifacts/opslens_ticket_classifier.joblib` is committed — it is ~232 KB).
2. Go to [share.streamlit.io](https://share.streamlit.io/) and click **Create app** → **Deploy a public app from GitHub**.
3. Select your repository and branch (`main`), and set **Main file path** to:
   - `app.py` (if `Day7/` is the repository root), or
   - `Day7/app.py` (if `Bootcampt/` is the repository root; in that case, also copy `.streamlit/config.toml` to the repository root's `.streamlit/config.toml` so Streamlit Cloud applies the theme).
4. Open **Advanced settings…** and select **Python 3.12** or **Python 3.13** (matching `scikit-learn==1.6.1` prebuilt wheels).
5. Click **Deploy**.

## Deploy to Render (Alternative)

### Option A — Render Blueprint (`render.yaml`)
1. Push `Day7/` as the repository root on GitHub.
2. In the [Render Dashboard](https://dashboard.render.com/), click **New +** → **Blueprint** and connect your GitHub repository.
3. Render automatically reads `render.yaml` (`PYTHON_VERSION=3.12.8`, `buildCommand`, `startCommand`, and `/_stcore/health`) and deploys the free web service.

### Option B — Manual Web Service (works for subfolder repos too)
1. In Render, click **New +** → **Web Service** and connect your GitHub repo.
2. Set:
   - **Root Directory:** leave blank (or `Day7` if deploying from `Bootcampt/`)
   - **Runtime:** Python 3
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `streamlit run app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true`
   - **Health Check Path:** `/_stcore/health`
   - **Environment Variable:** `PYTHON_VERSION` = `3.12.8`
3. Select the **Free** instance type and click **Deploy Web Service**.
