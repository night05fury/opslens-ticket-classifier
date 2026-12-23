"""Inference, triage gating, and exact linear explainability for OpsLens."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any

import joblib
import numpy as np
import pandas as pd

from opslens.evaluation import TEAMS


@dataclass(frozen=True)
class FeatureSignal:
    """Exact log-odds contribution of a matched TF-IDF feature."""

    feature: str
    source: str
    contribution: float


@dataclass(frozen=True)
class PredictionResult:
    """Structured triage prediction for a single IT support ticket."""

    category: str
    team: str
    confidence: float
    second_best_category: str | None
    second_best_team: str | None
    confidence_margin: float
    needs_review: bool
    review_reason: str | None
    probabilities: dict[str, float]
    top_word_signals: list[FeatureSignal]
    top_char_signals: list[FeatureSignal]
    latency_ms: float


@dataclass(frozen=True)
class ModelMetadata:
    """Runtime introspection metadata for the loaded scikit-learn pipeline."""

    classifier_name: str
    regularization_c: float | None
    classes: tuple[str, ...]
    word_vocab_size: int
    char_vocab_size: int
    total_features: int


def load_pipeline(path: str | Path) -> Any:
    """Load the serialized scikit-learn pipeline from disk."""
    artifact = joblib.load(path)
    return artifact["pipeline"] if isinstance(artifact, dict) else artifact


def extract_model_metadata(pipeline: Any) -> ModelMetadata:
    """Extract feature counts, classes, and hyperparameters from a fitted pipeline."""
    classifier = pipeline.named_steps.get("classifier") if hasattr(pipeline, "named_steps") else pipeline
    features = pipeline.named_steps.get("features") if hasattr(pipeline, "named_steps") else None

    word_vocab = 0
    char_vocab = 0
    if features is not None and hasattr(features, "transformer_list"):
        for name, transformer in features.transformer_list:
            vocab = getattr(transformer, "vocabulary_", {})
            if name == "word":
                word_vocab = len(vocab)
            elif name == "char":
                char_vocab = len(vocab)
    elif features is not None and hasattr(features, "vocabulary_"):
        word_vocab = len(features.vocabulary_)

    total_features = word_vocab + char_vocab
    if total_features == 0 and hasattr(classifier, "coef_"):
        total_features = int(classifier.coef_.shape[1])

    classes = tuple(str(c).lower() for c in getattr(classifier, "classes_", []))
    reg_c = getattr(classifier, "C", None)

    return ModelMetadata(
        classifier_name=type(classifier).__name__,
        regularization_c=float(reg_c) if reg_c is not None else None,
        classes=classes,
        word_vocab_size=word_vocab,
        char_vocab_size=char_vocab,
        total_features=total_features,
    )


def _evaluate_triage_policy(
    confidence: float,
    margin: float,
    confidence_threshold: float,
    margin_threshold: float,
) -> tuple[bool, str | None]:
    """Determine whether a prediction can auto-route or needs human review."""
    reasons: list[str] = []
    if confidence < confidence_threshold:
        reasons.append(
            f"confidence ({confidence:.1%}) is below the {confidence_threshold:.0%} auto-route threshold"
        )
    if margin < margin_threshold:
        reasons.append(
            f"top-2 margin ({margin:.1%}) is narrower than {margin_threshold:.0%}"
        )
    if reasons:
        return True, "Flagged for manual triage because " + " and ".join(reasons) + "."
    return False, None


def _extract_linear_signals(
    pipeline: Any,
    text: str,
    class_index: int,
    top_k: int = 5,
) -> tuple[list[FeatureSignal], list[FeatureSignal]]:
    """Compute exact per-feature log-odds contributions (x_i * w_{c,i}) for linear models."""
    if not hasattr(pipeline, "named_steps"):
        return [], []

    features = pipeline.named_steps.get("features")
    classifier = pipeline.named_steps.get("classifier")
    if features is None or classifier is None or not hasattr(classifier, "coef_"):
        return [], []
    if not hasattr(features, "get_feature_names_out"):
        return [], []

    vector = features.transform([text])
    weights = classifier.coef_[class_index]
    contributions = vector.multiply(weights).toarray().ravel()
    present_indices = np.flatnonzero(vector.toarray().ravel() > 0)
    feature_names = features.get_feature_names_out()

    word_signals: list[FeatureSignal] = []
    char_signals: list[FeatureSignal] = []

    for idx in present_indices:
        score = float(contributions[idx])
        if score <= 0:
            continue
        raw_name = str(feature_names[idx])
        if "__" in raw_name:
            source, token = raw_name.split("__", 1)
        else:
            source, token = "word", raw_name

        signal = FeatureSignal(feature=token, source=source, contribution=score)
        if source == "char":
            char_signals.append(signal)
        else:
            word_signals.append(signal)

    word_signals.sort(key=lambda s: s.contribution, reverse=True)
    char_signals.sort(key=lambda s: s.contribution, reverse=True)
    return word_signals[:top_k], char_signals[:top_k]


def predict_ticket(
    pipeline: Any,
    text: str,
    *,
    confidence_threshold: float = 0.75,
    margin_threshold: float = 0.15,
    top_k_signals: int = 5,
) -> PredictionResult:
    """Classify a single support ticket with probabilities, gating, and explainability."""
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("Ticket description cannot be empty.")

    start = time.perf_counter()
    if hasattr(pipeline, "predict_proba"):
        raw_probs = pipeline.predict_proba([cleaned])[0]
        classes = [str(c).lower() for c in pipeline.classes_]
        order = np.argsort(raw_probs)[::-1]
        best_idx = int(order[0])
        second_idx = int(order[1]) if len(order) > 1 else None

        category = classes[best_idx]
        confidence = float(raw_probs[best_idx])
        second_cat = classes[second_idx] if second_idx is not None else None
        second_prob = float(raw_probs[second_idx]) if second_idx is not None else 0.0
        margin = confidence - second_prob
        probabilities = {
            classes[int(i)]: float(raw_probs[int(i)]) for i in order
        }
    else:
        category = str(pipeline.predict([cleaned])[0]).lower()
        classes = [str(c).lower() for c in getattr(pipeline, "classes_", [category])]
        best_idx = classes.index(category) if category in classes else 0
        confidence = 1.0
        second_cat = None
        margin = 1.0
        probabilities = {category: 1.0}

    latency_ms = (time.perf_counter() - start) * 1000.0
    needs_review, review_reason = _evaluate_triage_policy(
        confidence=confidence,
        margin=margin,
        confidence_threshold=confidence_threshold,
        margin_threshold=margin_threshold,
    )
    word_signals, char_signals = _extract_linear_signals(
        pipeline, cleaned, best_idx, top_k=top_k_signals
    )

    return PredictionResult(
        category=category,
        team=TEAMS.get(category, category.title()),
        confidence=confidence,
        second_best_category=second_cat,
        second_best_team=TEAMS.get(second_cat, second_cat.title()) if second_cat else None,
        confidence_margin=margin,
        needs_review=needs_review,
        review_reason=review_reason,
        probabilities=probabilities,
        top_word_signals=word_signals,
        top_char_signals=char_signals,
        latency_ms=latency_ms,
    )


def predict_batch(
    pipeline: Any,
    texts: Sequence[str],
    *,
    confidence_threshold: float = 0.75,
    margin_threshold: float = 0.15,
) -> pd.DataFrame:
    """Vectorized batch classification with human-in-the-loop triage labels."""
    cleaned_texts = [str(t).strip() if t is not None else "" for t in texts]
    if not cleaned_texts:
        return pd.DataFrame(
            columns=[
                "description",
                "predicted_category",
                "suggested_team",
                "confidence",
                "runner_up_team",
                "margin",
                "triage_status",
            ]
        )

    classes = [str(c).lower() for c in pipeline.classes_]
    probs_matrix = pipeline.predict_proba(cleaned_texts)

    rows: list[dict[str, Any]] = []
    for text, probs in zip(cleaned_texts, probs_matrix):
        if not text:
            rows.append(
                {
                    "description": "",
                    "predicted_category": "unclassified",
                    "suggested_team": "Manual Triage",
                    "confidence": 0.0,
                    "runner_up_team": "-",
                    "margin": 0.0,
                    "triage_status": "Human review",
                }
            )
            continue

        order = np.argsort(probs)[::-1]
        best_idx = int(order[0])
        second_idx = int(order[1]) if len(order) > 1 else best_idx
        best_cat = classes[best_idx]
        second_cat = classes[second_idx]
        conf = float(probs[best_idx])
        margin = conf - float(probs[second_idx])
        needs_review, _ = _evaluate_triage_policy(
            conf, margin, confidence_threshold, margin_threshold
        )

        rows.append(
            {
                "description": text,
                "predicted_category": best_cat.title(),
                "suggested_team": TEAMS.get(best_cat, best_cat.title()),
                "confidence": conf,
                "runner_up_team": TEAMS.get(second_cat, second_cat.title()),
                "margin": margin,
                "triage_status": "Human review" if needs_review else "Auto-route",
            }
        )

    return pd.DataFrame(rows)
