from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from opslens import (  # noqa: E402
    BENCHMARK_SUMMARY,
    DATASET_SUMMARY,
    EXAMPLES,
    MODEL_COMPARISON,
    PER_CLASS_METRICS,
    TEAMS,
    TEAM_DETAILS,
    extract_model_metadata,
    get_sample_batch_dataframe,
    load_pipeline,
    predict_batch,
    predict_ticket,
)

st.set_page_config(
    page_title="OpsLens | IT Ticket Routing Classifier",
    page_icon=":material/support_agent:",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_PATH = ROOT_DIR / "artifacts" / "opslens_ticket_classifier.joblib"

st.session_state.setdefault("ticket", "")
st.session_state.setdefault("last_ticket", None)
st.session_state.setdefault("history", [])
st.session_state.setdefault("batch_df", None)
st.session_state.setdefault("batch_source", None)


@st.cache_resource
def get_model(path: str, modified_ns: int):
    return load_pipeline(path)


def clear_ticket_state() -> None:
    st.session_state.ticket = ""
    st.session_state.last_ticket = None


def invalidate_prediction() -> None:
    st.session_state.last_ticket = None


def use_example(text: str) -> None:
    st.session_state.ticket = text
    st.session_state.last_ticket = None


def load_sample_batch() -> None:
    st.session_state.batch_df = get_sample_batch_dataframe()
    st.session_state.batch_source = "Sample IT support queue (12 tickets)"


def clear_batch() -> None:
    st.session_state.batch_df = None
    st.session_state.batch_source = None


# Guard on missing model artifact before rendering interactive sections
if not MODEL_PATH.is_file():
    st.badge("OPSLENS / IT SUPPORT TRIAGE", icon=":material/support_agent:", color="primary")
    st.title("IT ticket routing & triage")
    st.error(
        f"Model artifact not found at `artifacts/{MODEL_PATH.name}`.",
        title="Missing model artifact",
        icon=":material/error:",
    )
    st.stop()

pipeline = get_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime_ns)
metadata = extract_model_metadata(pipeline)

# Sidebar: global triage policy controls + compact model metadata
with st.sidebar:
    st.header("Routing policy", icon=":material/tune:")
    st.caption(
        "Adjust auto-routing guardrails. Tickets below either threshold are flagged for human review."
    )
    confidence_threshold = st.slider(
        "Auto-route confidence threshold",
        min_value=0.50,
        max_value=0.95,
        value=0.75,
        step=0.05,
        format="percent",
        key="confidence_threshold",
        help="Minimum predicted probability required to route a ticket automatically.",
    )
    margin_threshold = st.slider(
        "Minimum top-2 margin",
        min_value=0.05,
        max_value=0.40,
        value=0.15,
        step=0.05,
        format="percent",
        key="margin_threshold",
        help="Minimum probability gap between the top-1 and top-2 teams.",
    )

    st.space("small")
    st.subheader("Active model", icon=":material/memory:")
    st.table(
        {
            "Classifier": f"{metadata.classifier_name} (C={metadata.regularization_c})",
            "Features": f"{metadata.total_features:,} TF-IDF",
            "Test accuracy": f"{BENCHMARK_SUMMARY['test_accuracy']:.1%}",
            "Test macro F1": f"{BENCHMARK_SUMMARY['test_macro_f1']:.3f}",
        },
        border="horizontal",
        alt="Active model summary with classifier, feature count, accuracy, and macro F1",
    )

# Page header
st.badge("OPSLENS / IT SUPPORT TRIAGE", icon=":material/support_agent:", color="primary")
st.title("IT ticket routing & triage")
st.write(
    "Classify incoming IT support tickets into the right support queue with confidence gating, "
    "exact linear feature explainability, and batch CSV triage."
)

tab_single, tab_batch, tab_model = st.tabs(
    [
        ":material/auto_awesome: Single ticket triage",
        ":material/upload_file: Batch CSV triage",
        ":material/analytics: Model card & evaluation",
    ],
    key="main_tabs",
)

# ---------------------------------------------------------------------------
# Tab 1: Single Ticket Triage
# ---------------------------------------------------------------------------
with tab_single:
    form_col, result_col = st.columns([1.1, 1.0], gap="large")

    with form_col:
        with st.card(
            "Ticket details",
            icon=":material/edit_note:",
            caption="Try a curated example (including typos or an ambiguous ticket) or enter your own.",
        ):
            with st.container(horizontal=True):
                for idx, (label, text) in enumerate(EXAMPLES.items()):
                    st.button(
                        label,
                        key=f"example_{idx}",
                        size="small",
                        on_click=use_example,
                        args=(text,),
                    )

            description = st.text_area(
                "Ticket description",
                key="ticket",
                height=160,
                max_chars=2000,
                placeholder="Describe what happened, which system was affected, and any error message...",
                on_change=invalidate_prediction,
            )

            with st.container(horizontal=True):
                submit_clicked = st.button(
                    "Suggest category",
                    key="suggest_category",
                    type="primary",
                    icon=":material/auto_awesome:",
                )
                st.button(
                    "Clear",
                    key="clear_ticket",
                    icon=":material/close:",
                    on_click=clear_ticket_state,
                )

            if submit_clicked:
                cleaned = description.strip()
                if not cleaned:
                    st.session_state.last_ticket = None
                    st.warning(
                        "Enter a ticket description first.",
                        icon=":material/warning:",
                    )
                else:
                    st.session_state.last_ticket = cleaned
                    quick_result = predict_ticket(
                        pipeline,
                        cleaned,
                        confidence_threshold=confidence_threshold,
                        margin_threshold=margin_threshold,
                    )
                    st.session_state.history.insert(
                        0,
                        {
                            "Ticket": cleaned[:90] + ("…" if len(cleaned) > 90 else ""),
                            "Team": [quick_result.team],
                            "Confidence": quick_result.confidence,
                            "Status": [
                                "Human review" if quick_result.needs_review else "Auto-route"
                            ],
                        },
                    )
                    st.session_state.history = st.session_state.history[:20]

    with result_col:
        with st.card(
            "Routing decision",
            icon=":material/alt_route:",
            caption="Live prediction, probability breakdown, and matched n-gram signals.",
            key="result",
        ):
            active_ticket = st.session_state.get("last_ticket")
            if active_ticket:
                result = predict_ticket(
                    pipeline,
                    active_ticket,
                    confidence_threshold=confidence_threshold,
                    margin_threshold=margin_threshold,
                )
                team_info = TEAM_DETAILS.get(result.category, {})

                if result.needs_review:
                    st.warning(
                        f"Suggested team: **{result.team}** (runner-up: {result.second_best_team}).\n\n"
                        f"{result.review_reason}",
                        title=f"Human review · {result.category.title()}",
                        icon=":material/flag:",
                    )
                else:
                    st.success(
                        f"Route to **{result.team}** · {team_info.get('sla', 'Standard SLA')}",
                        title=f"Auto-route · {result.category.title()}",
                        icon=":material/check_circle:",
                    )

                m1, m2, m3 = st.columns(3)
                m1.metric(
                    "Confidence",
                    f"{result.confidence:.1%}",
                    border=True,
                    height="stretch",
                )
                m2.metric(
                    "Top-2 margin",
                    f"{result.confidence_margin:.1%}",
                    border=True,
                    height="stretch",
                )
                m3.metric(
                    "Inference",
                    f"{result.latency_ms:.1f} ms",
                    border=True,
                    height="stretch",
                )

                if team_info.get("scope"):
                    st.caption(f"**Queue scope:** {team_info['scope']}")

                prob_df = pd.DataFrame(
                    [
                        {
                            "Team": TEAMS.get(cat, cat.title()),
                            "Probability": prob,
                        }
                        for cat, prob in reversed(list(result.probabilities.items()))
                    ]
                )
                st.echarts_chart(
                    {
                        "tooltip": {
                            "trigger": "axis",
                            "axisPointer": {"type": "shadow"},
                            "valueFormatter": "percent",
                        },
                        "grid": {
                            "left": 8,
                            "right": 44,
                            "top": 8,
                            "bottom": 8,
                            "containLabel": True,
                        },
                        "dataset": {"source": prob_df},
                        "xAxis": {
                            "type": "value",
                            "min": 0,
                            "max": 1,
                            "axisLabel": {"formatter": "percent"},
                        },
                        "yAxis": {"type": "category"},
                        "series": [
                            {
                                "type": "bar",
                                "name": "Probability",
                                "encode": {"x": "Probability", "y": "Team"},
                                "label": {
                                    "show": True,
                                    "position": "right",
                                    "formatter": "percent",
                                },
                            }
                        ],
                    },
                    height=180,
                    alt=(
                        f"Class probabilities across four support teams, highest for "
                        f"{result.team} at {result.confidence:.0%}"
                    ),
                )

                st.markdown("**Why this team?** Top positive TF-IDF signals (exact log-odds)")
                if result.top_word_signals:
                    word_badges = " ".join(
                        f":green-badge[`{sig.feature}` +{sig.contribution:.2f}]"
                        for sig in result.top_word_signals
                    )
                    st.markdown(word_badges)
                else:
                    st.caption("No strong word n-gram matches; relying on character n-grams.")

                if result.top_char_signals:
                    char_summary = ", ".join(
                        f"`{sig.feature.strip() or sig.feature}` (+{sig.contribution:.2f})"
                        for sig in result.top_char_signals[:4]
                    )
                    st.caption(f"Character n-grams (`char_wb` 3–5, typo-resilient): {char_summary}")
            else:
                st.info(
                    "Choose an example (try **Typo-heavy VPN** or **Ambiguous ticket**) "
                    "or describe an IT issue, then click **Suggest category**.",
                    icon=":material/info:",
                )

    if st.session_state.history:
        st.space("small")
        with st.expander(
            f"Session triage log ({len(st.session_state.history)})",
            icon=":material/history:",
        ):
            history_df = pd.DataFrame(st.session_state.history)
            st.dataframe(
                history_df,
                hide_index=True,
                column_config={
                    "Team": st.column_config.MultiselectColumn(
                        "Team",
                        options=list(TEAMS.values()),
                        color="auto",
                    ),
                    "Confidence": st.column_config.ProgressColumn(
                        "Confidence",
                        min_value=0.0,
                        max_value=1.0,
                        format="percent",
                    ),
                    "Status": st.column_config.MultiselectColumn(
                        "Status",
                        options=["Auto-route", "Human review"],
                        color=["green", "orange"],
                    ),
                },
                alt="Recent IT tickets classified during this session",
            )

# ---------------------------------------------------------------------------
# Tab 2: Batch CSV Triage
# ---------------------------------------------------------------------------
with tab_batch:
    upload_col, action_col = st.columns([2.2, 1.0], vertical_alignment="bottom")
    with upload_col:
        uploaded_file = st.file_uploader(
            "Upload ticket CSV",
            type=["csv"],
            key="batch_upload",
            help="Upload a CSV containing a text column such as 'description' or 'ticket'.",
        )
    with action_col:
        with st.container(horizontal=True):
            st.button(
                "Load sample queue",
                key="load_sample_batch",
                type="primary",
                icon=":material/dataset:",
                on_click=load_sample_batch,
            )
            st.button(
                "Clear queue",
                key="clear_batch",
                icon=":material/delete_outline:",
                on_click=clear_batch,
            )

    active_batch_df: pd.DataFrame | None = None
    active_source: str | None = None
    if uploaded_file is not None:
        try:
            active_batch_df = pd.read_csv(uploaded_file)
            active_source = f"Uploaded file: {uploaded_file.name}"
        except Exception as exc:
            st.error(
                f"Could not read CSV file: {exc}",
                title="CSV read error",
                icon=":material/error:",
            )
    elif st.session_state.batch_df is not None:
        active_batch_df = st.session_state.batch_df
        active_source = st.session_state.batch_source

    if active_batch_df is not None and not active_batch_df.empty:
        text_candidates = [
            col
            for col in active_batch_df.columns
            if active_batch_df[col].dtype == "object"
            or pd.api.types.is_string_dtype(active_batch_df[col])
        ]
        if not text_candidates:
            st.warning(
                "No text columns were detected in this CSV.",
                icon=":material/warning:",
            )
        else:
            default_col_idx = 0
            for idx, col in enumerate(text_candidates):
                if col.lower() in {"description", "ticket", "text", "issue", "summary"}:
                    default_col_idx = idx
                    break

            st.caption(active_source or "")
            text_col = st.selectbox(
                "Ticket text column",
                options=text_candidates,
                index=default_col_idx,
                key="batch_text_column",
            )

            preds_df = predict_batch(
                pipeline,
                active_batch_df[text_col].fillna("").astype(str).tolist(),
                confidence_threshold=confidence_threshold,
                margin_threshold=margin_threshold,
            )

            export_df = active_batch_df.reset_index(drop=True).copy()
            export_df["predicted_category"] = preds_df["predicted_category"]
            export_df["suggested_team"] = preds_df["suggested_team"]
            export_df["confidence"] = preds_df["confidence"].round(4)
            export_df["runner_up_team"] = preds_df["runner_up_team"]
            export_df["margin"] = preds_df["margin"].round(4)
            export_df["triage_status"] = preds_df["triage_status"]

            total_rows = len(export_df)
            auto_count = int((export_df["triage_status"] == "Auto-route").sum())
            review_count = total_rows - auto_count
            mean_conf = float(export_df["confidence"].mean())

            with st.grid(4):
                st.metric("Tickets processed", f"{total_rows:,}", border=True, height="stretch")
                st.metric(
                    "Auto-routed",
                    f"{auto_count:,}",
                    f"{auto_count / total_rows:.0%} of queue",
                    delta_color="off",
                    border=True,
                    height="stretch",
                )
                st.metric(
                    "Human review",
                    f"{review_count:,}",
                    f"{review_count / total_rows:.0%} flagged",
                    delta_color="off",
                    border=True,
                    height="stretch",
                )
                st.metric("Mean confidence", f"{mean_conf:.1%}", border=True, height="stretch")

            chart_col, table_col = st.columns([1.0, 1.8], gap="large")
            with chart_col:
                with st.card("Queue volume by team", icon=":material/bar_chart:"):
                    counts_df = (
                        export_df["suggested_team"]
                        .value_counts()
                        .rename_axis("Team")
                        .reset_index(name="Tickets")
                    )
                    st.echarts_chart(
                        {
                            "tooltip": {
                                "trigger": "axis",
                                "axisPointer": {"type": "shadow"},
                            },
                            "grid": {
                                "left": 8,
                                "right": 16,
                                "top": 20,
                                "bottom": 12,
                                "containLabel": True,
                            },
                            "dataset": {"source": counts_df},
                            "xAxis": {"type": "category"},
                            "yAxis": {"type": "value", "minInterval": 1},
                            "series": [
                                {
                                    "type": "bar",
                                    "name": "Tickets",
                                    "encode": {"x": "Team", "y": "Tickets"},
                                    "label": {"show": True, "position": "top"},
                                }
                            ],
                        },
                        height=280,
                        alt="Number of tickets routed to each support team in the current batch",
                    )

            with table_col:
                with st.card("Routed ticket queue", icon=":material/table_chart:") as card:
                    card.header_extras.download_button(
                        "Download CSV",
                        data=export_df.to_csv(index=False).encode("utf-8"),
                        file_name="opslens_routed_tickets.csv",
                        mime="text/csv",
                        icon=":material/download:",
                        key="download_batch_csv",
                    )
                    display_df = export_df.copy()
                    display_df["suggested_team"] = display_df["suggested_team"].map(lambda v: [v])
                    display_df["triage_status"] = display_df["triage_status"].map(lambda v: [v])
                    st.dataframe(
                        display_df,
                        hide_index=True,
                        column_config={
                            "suggested_team": st.column_config.MultiselectColumn(
                                "Suggested team",
                                options=list(TEAMS.values()) + ["Manual Triage"],
                                color="auto",
                            ),
                            "confidence": st.column_config.ProgressColumn(
                                "Confidence",
                                min_value=0.0,
                                max_value=1.0,
                                format="percent",
                            ),
                            "margin": st.column_config.NumberColumn(
                                "Margin",
                                format="percent",
                            ),
                            "triage_status": st.column_config.MultiselectColumn(
                                "Triage status",
                                options=["Auto-route", "Human review"],
                                color=["green", "orange"],
                            ),
                        },
                        alt="Batch ticket predictions with confidence scores, margins, and triage actions",
                    )
    else:
        st.info(
            "Click **Load sample queue** to test 12 realistic tickets immediately (including typos "
            "and ambiguous edge cases), or upload your own CSV with a `description` column.",
            icon=":material/info:",
        )

# ---------------------------------------------------------------------------
# Tab 3: Model Card & Evaluation
# ---------------------------------------------------------------------------
with tab_model:
    with st.grid(4):
        st.metric(
            "Held-out accuracy",
            f"{BENCHMARK_SUMMARY['test_accuracy']:.1%}",
            f"+{BENCHMARK_SUMMARY['test_accuracy'] - BENCHMARK_SUMMARY['baseline_accuracy']:.1%} vs baseline",
            border=True,
            height="stretch",
        )
        st.metric(
            "Held-out macro F1",
            f"{BENCHMARK_SUMMARY['test_macro_f1']:.3f}",
            f"+{BENCHMARK_SUMMARY['test_macro_f1'] - BENCHMARK_SUMMARY['baseline_macro_f1']:.3f} vs baseline",
            border=True,
            height="stretch",
        )
        st.metric(
            "4-fold CV macro F1",
            f"{BENCHMARK_SUMMARY['cv_macro_f1']:.3f}",
            "StratifiedGroupKFold",
            delta_color="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "TF-IDF features",
            f"{metadata.total_features:,}",
            f"{metadata.word_vocab_size:,} word + {metadata.char_vocab_size:,} char",
            delta_color="off",
            border=True,
            height="stretch",
        )

    arch_col, perf_col = st.columns([1.0, 1.15], gap="large")

    with arch_col:
        with st.card(
            "Pipeline architecture",
            icon=":material/account_tree:",
            caption="Leakage-free feature union with linear inference and confidence gating.",
        ):
            st.mermaid_chart(
                """
                flowchart TD
                    A["Raw IT Ticket Text"] --> B["Word TF-IDF (1-2 n-grams · 1,301)"]
                    A --> C["Char TF-IDF (char_wb 3-5 · 3,140)"]
                    B --> D["FeatureUnion (4,441 features)"]
                    C --> D
                    D --> E["LogisticRegression (C=0.5)"]
                    E --> F{"Confidence & Margin Gate"}
                    F -->|"Meets thresholds"| G["Auto-route to Support Team"]
                    F -->|"Low conf / narrow margin"| H["Flag for Human Triage"]
                """,
                alt="OpsLens ML pipeline from raw ticket text through word and character TF-IDF feature union, logistic regression, and confidence gate",
            )
            st.table(
                {
                    "Usable dataset": f"{DATASET_SUMMARY['usable_tickets']:,} tickets (4 balanced classes)",
                    "Train / Test split": (
                        f"{DATASET_SUMMARY['train_tickets']:,} train / "
                        f"{DATASET_SUMMARY['test_tickets']:,} held-out test"
                    ),
                    "Split method": str(DATASET_SUMMARY["split_strategy"]),
                    "Model selection": str(DATASET_SUMMARY["inner_cv"]),
                },
                border="horizontal",
                alt="Dataset and cross-validation configuration summary",
            )

    with perf_col:
        with st.card(
            "Held-out per-class evaluation",
            icon=":material/bar_chart:",
            caption=f"Evaluated on {DATASET_SUMMARY['test_tickets']:,} unseen scenario-grouped tickets.",
        ):
            metrics_df = pd.DataFrame(PER_CLASS_METRICS)
            chart_df = metrics_df[["Category", "Precision", "Recall", "F1"]]
            st.echarts_chart(
                {
                    "legend": {"top": 0},
                    "tooltip": {
                        "trigger": "axis",
                        "axisPointer": {"type": "shadow"},
                        "valueFormatter": "percent",
                    },
                    "grid": {
                        "left": 8,
                        "right": 16,
                        "top": 36,
                        "bottom": 12,
                        "containLabel": True,
                    },
                    "dataset": {"source": chart_df},
                    "xAxis": {"type": "category"},
                    "yAxis": {
                        "type": "value",
                        "min": 0,
                        "max": 1,
                        "axisLabel": {"formatter": "percent"},
                    },
                    "series": [
                        {
                            "type": "bar",
                            "name": "Precision",
                            "encode": {"x": "Category", "y": "Precision"},
                        },
                        {
                            "type": "bar",
                            "name": "Recall",
                            "encode": {"x": "Category", "y": "Recall"},
                        },
                        {
                            "type": "bar",
                            "name": "F1",
                            "encode": {"x": "Category", "y": "F1"},
                        },
                    ],
                },
                height=260,
                alt="Held-out precision, recall, and F1 scores by ticket category, ranging from 89% to 98%",
            )

            st.dataframe(
                metrics_df,
                hide_index=True,
                column_config={
                    "Precision": st.column_config.NumberColumn(format="percent"),
                    "Recall": st.column_config.NumberColumn(format="percent"),
                    "F1": st.column_config.NumberColumn(format="percent"),
                    "Support": st.column_config.NumberColumn(format="%d"),
                },
                alt="Held-out precision, recall, F1 score, and test ticket support per category",
            )

    st.space("small")
    dec_left, dec_right = st.columns(2, gap="large")
    with dec_left:
        with st.card("Data quality & leakage prevention", icon=":material/verified:"):
            st.markdown(
                """
                - **Label normalization:** Standardized noisy raw labels (`' NETWORK '`, `'Net'`, `'App'`, `'DB'`, `'Access Mgmt'`), removed duplicates, and dropped incomplete records to produce **8,800** clean, balanced tickets (~25% per class).
                - **Zero-leakage splitting:** Used `StratifiedGroupKFold` grouped on `scenario_group` rather than a random split, guaranteeing **zero overlap** of scenario templates or case-folded text between train (6,986) and held-out test (1,814).
                - **Honest baseline comparison:** Benchmarked against a `DummyClassifier` (`14.9%` accuracy / `0.065` macro F1) and evaluated candidate models (`LogisticRegression`, `ComplementNB`) with 4-fold grouped `GridSearchCV`.
                """
            )

    with dec_right:
        with st.card("Production design & limitations", icon=":material/shield:"):
            st.markdown(
                """
                - **Typo resilience:** Combining word `(1, 2)` and `char_wb (3, 5)` TF-IDF features preserves routing accuracy on misspellings (e.g., `"disconnectes"`, `"generationg"`) and technical fragments.
                - **Exact explainability:** Because inference uses linear `LogisticRegression`, each prediction exposes exact per-feature log-odds (`x_i * w_{c,i}`) with sub-5 ms CPU latency and zero LLM/API cost.
                - **Human-in-the-loop guardrail:** Short, context-free tickets (e.g., *"We are blocked again"*) yield low probability or narrow top-2 margins and are routed to manual triage instead of silently misassigned.
                """
            )

    with st.expander("Baseline vs. selected pipeline benchmark", icon=":material/compare:"):
        st.dataframe(
            pd.DataFrame(MODEL_COMPARISON),
            hide_index=True,
            column_config={
                "Held-out Accuracy": st.column_config.NumberColumn(format="percent"),
                "Held-out Macro F1": st.column_config.NumberColumn(format="%.3f"),
            },
            alt="Comparison between most-frequent baseline classifier and selected TF-IDF logistic regression pipeline",
        )

st.caption("OpsLens · End-to-end IT ticket routing classifier (TF-IDF + Logistic Regression)")
