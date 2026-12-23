from __future__ import annotations

from pathlib import Path

import pytest

from opslens import (
    TEAMS,
    extract_model_metadata,
    get_sample_batch_dataframe,
    load_pipeline,
    predict_batch,
    predict_ticket,
)

MODEL_PATH = Path(__file__).resolve().parents[1] / "artifacts" / "opslens_ticket_classifier.joblib"


@pytest.fixture(scope="module")
def pipeline():
    assert MODEL_PATH.is_file(), f"Expected model artifact at {MODEL_PATH}"
    return load_pipeline(MODEL_PATH)


def test_model_metadata_matches_trained_pipeline(pipeline) -> None:
    meta = extract_model_metadata(pipeline)
    assert meta.classifier_name == "LogisticRegression"
    assert meta.regularization_c == pytest.approx(0.5)
    assert set(meta.classes) == set(TEAMS.keys())
    assert meta.word_vocab_size == 1301
    assert meta.char_vocab_size == 3140
    assert meta.total_features == 4441


@pytest.mark.parametrize(
    ("description", "expected_category", "expected_team"),
    [
        (
            "My VPN connection drops every time I join a video call.",
            "network",
            "Network Support",
        ),
        (
            "My password reset link expired and I cannot sign in.",
            "access",
            "Access Support",
        ),
        (
            "The web app freezes when I submit a form.",
            "application",
            "Application Support",
        ),
        (
            "The database query is waiting for a locked table.",
            "database",
            "Database Support",
        ),
    ],
)
def test_predict_ticket_routes_each_support_category(
    pipeline, description: str, expected_category: str, expected_team: str
) -> None:
    result = predict_ticket(pipeline, description)
    assert result.category == expected_category
    assert result.team == expected_team
    assert result.confidence >= 0.85
    assert result.needs_review is False
    assert result.review_reason is None
    assert sum(result.probabilities.values()) == pytest.approx(1.0, abs=1e-6)
    assert result.top_word_signals
    assert result.top_word_signals == sorted(
        result.top_word_signals, key=lambda s: s.contribution, reverse=True
    )


def test_typo_heavy_ticket_still_routes_with_char_ngrams(pipeline) -> None:
    result = predict_ticket(pipeline, "My VPN disconnectes everytime i join a call.")
    assert result.category == "network"
    assert result.confidence >= 0.75
    assert result.top_char_signals


def test_ambiguous_ticket_triggers_human_review_gate(pipeline) -> None:
    result = predict_ticket(
        pipeline,
        "We are blocked again. I can share a screenshot.",
        confidence_threshold=0.75,
        margin_threshold=0.15,
    )
    assert result.needs_review is True
    assert result.review_reason is not None
    assert result.confidence < 0.75


def test_empty_ticket_raises_value_error(pipeline) -> None:
    with pytest.raises(ValueError, match="empty"):
        predict_ticket(pipeline, "   ")


def test_predict_batch_returns_complete_triage_schema(pipeline) -> None:
    sample_df = get_sample_batch_dataframe()
    out = predict_batch(pipeline, sample_df["description"].tolist())
    assert len(out) == len(sample_df)
    expected_cols = {
        "description",
        "predicted_category",
        "suggested_team",
        "confidence",
        "runner_up_team",
        "margin",
        "triage_status",
    }
    assert expected_cols.issubset(out.columns)
    assert "Auto-route" in set(out["triage_status"])
    assert "Human review" in set(out["triage_status"])
