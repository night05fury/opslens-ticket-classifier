"""Evaluation benchmarks, team taxonomy, and sample datasets for OpsLens.

All evaluation figures reflect the actual held-out test results produced in
``Ops_Lens.ipynb`` using scenario-grouped splits (``StratifiedGroupKFold``).
"""

from __future__ import annotations

import pandas as pd

TEAMS: dict[str, str] = {
    "application": "Application Support",
    "network": "Network Support",
    "database": "Database Support",
    "access": "Access Support",
}

TEAM_DETAILS: dict[str, dict[str, str]] = {
    "application": {
        "team": "Application Support",
        "scope": "Web portal crashes, UI freezes, form errors, report generation failures.",
        "sla": "P2 · 4h response",
    },
    "network": {
        "team": "Network Support",
        "scope": "VPN disconnects, Wi-Fi instability, DNS timeouts, firewall & latency issues.",
        "sla": "P1 · 1h response",
    },
    "database": {
        "team": "Database Support",
        "scope": "Blocked SQL queries, table locks, slow indexes, connection pool exhaustion.",
        "sla": "P1 · 2h response",
    },
    "access": {
        "team": "Access Support",
        "scope": "Expired password resets, locked accounts, SSO/MFA failures, role permissions.",
        "sla": "P2 · 2h response",
    },
}

EXAMPLES: dict[str, str] = {
    "VPN drops": "My VPN connection drops every time I join a video call.",
    "Sign-in blocked": "My password reset link expired and I cannot sign in.",
    "Portal freezes": "The web app freezes when I submit a form.",
    "Query blocked": "The database query is waiting for a locked table.",
    "Typo-heavy VPN": "My VPN disconnectes everytime i join a call and the connection drops.",
    "Ambiguous ticket": "We are blocked again. I can share a screenshot.",
}

DATASET_SUMMARY: dict[str, int | str] = {
    "usable_tickets": 8800,
    "train_tickets": 6986,
    "test_tickets": 1814,
    "classes": 4,
    "split_strategy": "5-fold StratifiedGroupKFold on scenario_group (zero text/scenario overlap)",
    "inner_cv": "4-fold StratifiedGroupKFold GridSearchCV optimizing macro F1",
}

BENCHMARK_SUMMARY: dict[str, float] = {
    "baseline_accuracy": 0.149,
    "baseline_macro_f1": 0.065,
    "cv_macro_f1": 0.875,
    "test_accuracy": 0.942,
    "test_macro_f1": 0.936,
}

MODEL_COMPARISON: list[dict[str, str | float]] = [
    {
        "Model": "Baseline (DummyClassifier · most_frequent)",
        "Features": "None",
        "Held-out Accuracy": 0.149,
        "Held-out Macro F1": 0.065,
    },
    {
        "Model": "Selected Pipeline (LogisticRegression · C=0.5)",
        "Features": "Word (1–2) + Char (3–5) TF-IDF",
        "Held-out Accuracy": 0.942,
        "Held-out Macro F1": 0.936,
    },
]

PER_CLASS_METRICS: list[dict[str, str | float | int]] = [
    {
        "Category": "Application",
        "Team": "Application Support",
        "Precision": 0.98,
        "Recall": 0.95,
        "F1": 0.96,
        "Support": 638,
    },
    {
        "Category": "Access",
        "Team": "Access Support",
        "Precision": 0.92,
        "Recall": 0.96,
        "F1": 0.94,
        "Support": 514,
    },
    {
        "Category": "Network",
        "Team": "Network Support",
        "Precision": 0.96,
        "Recall": 0.93,
        "F1": 0.94,
        "Support": 392,
    },
    {
        "Category": "Database",
        "Team": "Database Support",
        "Precision": 0.89,
        "Recall": 0.91,
        "F1": 0.90,
        "Support": 270,
    },
]

SAMPLE_BATCH_TICKETS: list[dict[str, str]] = [
    {
        "ticket_id": "OPX-1001",
        "description": "My VPN connection drops every time I join a video call.",
    },
    {
        "ticket_id": "OPX-1002",
        "description": "My password reset link expired before I could use it.",
    },
    {
        "ticket_id": "OPX-1003",
        "description": "The checkout form clears when I click the submit button.",
    },
    {
        "ticket_id": "OPX-1004",
        "description": "An update query is blocked by a table lock on the orders database.",
    },
    {
        "ticket_id": "OPX-1005",
        "description": "Office Wi-Fi keeps dropping packets and DNS resolution times out.",
    },
    {
        "ticket_id": "OPX-1006",
        "description": "Unable to sign in after MFA prompt; account says access denied.",
    },
    {
        "ticket_id": "OPX-1007",
        "description": "My internet is stable but the web dashboard freezes when generating reports.",
    },
    {
        "ticket_id": "OPX-1008",
        "description": "Database connection pool exhausted during nightly ETL batch write.",
    },
    {
        "ticket_id": "OPX-1009",
        "description": "My VPN disconnectes everytime i join a call.",
    },
    {
        "ticket_id": "OPX-1010",
        "description": "I requested premium role access yesterday but my account is still blocked.",
    },
    {
        "ticket_id": "OPX-1011",
        "description": "We are blocked again. I can share a screenshot.",
    },
    {
        "ticket_id": "OPX-1012",
        "description": "It works on some attempts only. It started after yesterday.",
    },
]


def get_sample_batch_dataframe() -> pd.DataFrame:
    """Return a fresh copy of the sample ticket queue for batch triage demos."""
    return pd.DataFrame(SAMPLE_BATCH_TICKETS)
