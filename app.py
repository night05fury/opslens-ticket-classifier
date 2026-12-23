from pathlib import Path

import joblib
import streamlit as st

st.set_page_config(
    page_title="OpsLens | Ticket Routing Classifier by Imarticus",
    page_icon=":material/support_agent:",
    layout="wide",
)

MODEL_PATH = (
    Path(__file__).resolve().parent / "artifacts" / "opslens_ticket_classifier.joblib"
)

TEAMS = {
    "application": "Application Support",
    "network": "Network Support",
    "database": "Database Support",
    "access": "Access Support",
}

EXAMPLES = {
    "VPN drops": "My VPN connection drops every time I join a video call.",
    "Sign-in blocked": "My password reset link expired and I cannot sign in.",
    "Portal freezes": "The web app freezes when I submit a form.",
    "Query blocked": "The database query is waiting for a locked table.",
}

st.session_state.setdefault("ticket", "")
st.session_state.setdefault("category", None)
st.session_state.setdefault("confidence", None)


@st.cache_resource
def load_model(path: str, modified_ns: int):
    artifact = joblib.load(path)
    return artifact["pipeline"] if isinstance(artifact, dict) else artifact


def clear_prediction() -> None:
    st.session_state.category = None
    st.session_state.confidence = None


def use_example(text: str) -> None:
    st.session_state.ticket = text
    clear_prediction()


st.badge("OPSLENS / IT SUPPORT", icon=":material/support_agent:", color="primary")
st.title("Which team should handle this ticket?")
st.write(
    "Describe an IT support issue to get a suggested routing category and support team."
)

if not MODEL_PATH.is_file():
    st.error(
        f"Model artifact not found at `{MODEL_PATH.name}` inside `artifacts/`.",
        title="Missing model artifact",
        icon=":material/error:",
    )
    st.stop()

form_col, result_col = st.columns([3, 2], gap="large")

with form_col:
    with st.container(border=True):
        st.subheader("Ticket details")
        st.caption("Choose an example ticket or enter your own description.")

        with st.container(horizontal=True):
            for idx, (label, text) in enumerate(EXAMPLES.items()):
                st.button(
                    label,
                    key=f"example_{idx}",
                    on_click=use_example,
                    args=(text,),
                )

        description = st.text_area(
            "Ticket description",
            key="ticket",
            height=150,
            max_chars=2000,
            placeholder="What happened, and which system was affected?",
            on_change=clear_prediction,
        )

        if st.button(
            "Suggest category",
            key="suggest_category",
            type="primary",
            icon=":material/auto_awesome:",
        ):
            cleaned = description.strip()
            clear_prediction()
            if not cleaned:
                st.warning(
                    "Enter a ticket description first.",
                    icon=":material/warning:",
                )
            else:
                model = load_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime_ns)
                prediction = model.predict([cleaned])[0]
                st.session_state.category = str(prediction).lower()
                if hasattr(model, "predict_proba"):
                    probabilities = model.predict_proba([cleaned])[0]
                    st.session_state.confidence = float(probabilities.max())

with result_col:
    with st.container(border=True, key="result"):
        st.subheader("Routing suggestion")
        category = st.session_state.get("category")
        confidence = st.session_state.get("confidence")

        if category:
            team = TEAMS.get(category, category.title())
            st.success(
                f"Suggested team: **{team}**",
                title=category.title(),
                icon=":material/check_circle:",
            )
            if confidence is not None:
                st.metric("Model confidence", f"{confidence:.1%}")
            st.caption("Review the AI suggestion before assigning the ticket.")
        else:
            st.info(
                "Choose an example or describe an issue, then click **Suggest category**.",
                icon=":material/info:",
            )

st.caption("Imarticus OpsLens project — IT ticket routing classifier")
