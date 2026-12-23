# OpsLens — IT Ticket Routing & Triage Classifier

[![Live App](https://img.shields.io/badge/Live%20Demo-Streamlit%20Cloud-013220?style=flat&logo=streamlit)](https://opslens-ticket-classifier.streamlit.app/)
[![CI](https://github.com/night05fury/opslens-ticket-classifier/actions/workflows/ci.yml/badge.svg)](https://github.com/night05fury/opslens-ticket-classifier/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/Python-3.12%2B-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn 1.6.1](https://img.shields.io/badge/scikit--learn-1.6.1-F7931E?style=flat&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)

An end-to-end NLP classification and triage application that routes incoming IT support tickets to **Application Support**, **Network Support**, **Database Support**, or **Access Support** with **confidence/margin guardrails**, **exact linear feature explainability**, and **batch CSV triage**.

**Live Demo:** https://opslens-ticket-classifier.streamlit.app/

---

## Why This Project Matters

Manual IT ticket triage delays incident response and wastes engineering hours when tickets land in the wrong queue. OpsLens addresses this with a fast, interpretable, CPU-friendly ML pipeline designed for production reliability rather than raw demo accuracy:

- **Zero-leakage evaluation:** Split by `scenario_group` via `StratifiedGroupKFold` (zero overlap of scenario templates or case-folded descriptions between train and held-out test).
- **Typo resilience:** Combines word `(1, 2)` and word-boundary character `char_wb (3, 5)` TF-IDF features (`4,441` total features) so misspelled tickets like *"My VPN disconnectes everytime i join a call"* still route accurately.
- **Exact model explainability:** Extracts per-feature log-odds contributions (`x_i * w_{c,i}`) directly from the fitted `LogisticRegression` weights — showing the exact word and character n-grams driving each decision with sub-5 ms CPU latency.
- **Human-in-the-loop triage gate:** Configurable confidence threshold and top-2 probability margin guardrails flag ambiguous tickets (e.g., *"We are blocked again. I can share a screenshot."*) for manual review instead of silently misrouting them.
- **Single & batch workflows:** Supports interactive single-ticket inspection, session triage history, and bulk CSV classification with downloadable routed output.

---

## System Architecture

```mermaid
flowchart LR
    A["Raw IT Ticket"] --> B["Word TF-IDF\n(1-2 n-grams · 1,301)"]
    A --> C["Char TF-IDF\n(char_wb 3-5 · 3,140)"]
    B --> D["FeatureUnion\n(4,441 features)"]
    C --> D
    D --> E["LogisticRegression\n(C=0.5, L2)"]
    E --> F{"Confidence &\nMargin Gate"}
    F -->|"Passes thresholds"| G["Auto-route to Queue"]
    F -->|"Low conf / narrow margin"| H["Human Triage Review"]
```

---

## Held-Out Evaluation Results

Evaluated on **1,814 unseen tickets** held out by `scenario_group` (`6,986` training / `8,800` total cleaned tickets across 4 balanced classes):

| Model | Features | Held-out Accuracy | Held-out Macro F1 |
| --- | --- | ---: | ---: |
| Baseline (`DummyClassifier`, `most_frequent`) | None | 14.9% | 0.065 |
| **Selected Pipeline (`LogisticRegression`, `C=0.5`)** | **Word (1–2) + Char (3–5) TF-IDF** | **94.2%** | **0.936** |

*4-fold `StratifiedGroupKFold` CV mean macro F1 during `GridSearchCV` (comparing `LogisticRegression` and `ComplementNB` across word-only vs. word+char features): **0.875**.*

### Per-Class Held-Out Performance

| Category | Routing Team | Precision | Recall | F1 Score | Support |
| --- | --- | ---: | ---: | ---: | ---: |
| Application | Application Support | 98% | 95% | 0.96 | 638 |
| Access | Access Support | 92% | 96% | 0.94 | 514 |
| Network | Network Support | 96% | 93% | 0.94 | 392 |
| Database | Database Support | 89% | 91% | 0.90 | 270 |

---

## Project Structure

```text
.
├── app.py                              # Streamlit 3-tab UI (Single Triage, Batch CSV, Model Card)
├── src/opslens/
│   ├── __init__.py
│   ├── classifier.py                   # Inference, confidence/margin gating, linear explainability, batch scoring
│   └── evaluation.py                   # Verified benchmark metrics, team taxonomy, sample queue
├── artifacts/
│   └── opslens_ticket_classifier.joblib # Fitted scikit-learn 1.6.1 pipeline
├── tests/
│   ├── test_classifier.py              # Unit tests for model inference, explainability, gating, batch scoring
│   └── test_app.py                     # Headless Streamlit AppTest UI integration tests
├── .streamlit/config.toml              # Dual light/dark theme & headless server configuration
├── .github/workflows/ci.yml            # GitHub Actions CI running pytest on Python 3.12
├── render.yaml                         # Render Blueprint for one-click web service deployment
├── requirements.txt                    # Production runtime dependencies
├── requirements-dev.txt                # Development & CI test dependencies
├── pyproject.toml                      # Pytest configuration
└── Ops_Lens.ipynb                      # Exploratory data analysis, cleaning, CV, and model export notebook
```

---

## Run Locally

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements-dev.txt
streamlit run app.py
```

## Run Automated Tests

```bash
pytest -v
```

The test suite verifies:
- Pipeline metadata integrity (`4,441` features, `LogisticRegression(C=0.5)`, all 4 classes)
- Routing accuracy across all 4 categories + typo-heavy robustness via character n-grams
- Human-in-the-loop review flagging on ambiguous tickets
- Exact linear explainability signal ordering and batch triage DataFrame schema
- End-to-end Streamlit UI workflows via `streamlit.testing.v1.AppTest`

---

## Deployment

### Streamlit Community Cloud (Live)
1. Connect this repository on [share.streamlit.io](https://share.streamlit.io/).
2. Set **Branch** to `main`, **Main file path** to `app.py`, and **Python version** to `3.12` (or `3.13`) in **Advanced settings**.

### Render (Blueprint Ready)
1. In the [Render Dashboard](https://dashboard.render.com/), choose **New + → Blueprint** and connect this repository.
2. Render reads `render.yaml` (`PYTHON_VERSION=3.12.8`, `/_stcore/health`, and `streamlit run app.py`).
