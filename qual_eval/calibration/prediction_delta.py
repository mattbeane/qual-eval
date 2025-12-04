"""
Prediction Delta - Compare blind assessment to rubric scores.

When blind summaries consistently predict lower scores than the rubric
produces, the rubric is likely too lenient. Large deltas indicate
calibration issues.
"""

import json
from dataclasses import dataclass
from typing import Optional

import anthropic

from ..discovery.blind_summary import BlindSummary
from ..measurement.rubric import Rubric


@dataclass
class ScorePrediction:
    """Predicted scores based on a blind summary."""

    content_id: str
    predicted_scores: dict[str, float]  # criterion_id -> predicted score
    confidence: dict[str, str]  # criterion_id -> "high"/"medium"/"low"
    reasoning: dict[str, str]  # criterion_id -> reasoning


@dataclass
class PredictionDeltaReport:
    """Report comparing predicted vs actual scores."""

    content_id: str
    predicted_scores: dict[str, float]
    actual_scores: dict[str, float]
    deltas: dict[str, float]  # predicted - actual
    max_delta: float
    mean_delta: float
    interpretation: str  # "lenient", "strict", "calibrated"


async def predict_scores_from_summary(
    blind_summary: BlindSummary,
    rubric: Rubric,
    model: str = "claude-sonnet-4-20250514",
) -> ScorePrediction:
    """
    Given ONLY a blind summary (not the original content),
    predict what scores the content would receive on each criterion.

    This tests whether the qualitative assessment is consistent
    with the rubric's scoring.
    """
    client = anthropic.Anthropic()

    criteria_info = "\n".join([
        f"- {c.name} (0-{c.max_points} points): {c.description}"
        for c in rubric.auto_gradable_criteria
    ])

    prompt = f"""Based on this summary of content, predict scores for each rubric criterion.

SUMMARY:
{blind_summary.summary}

Key Strengths: {', '.join(blind_summary.key_strengths)}
Key Weaknesses: {', '.join(blind_summary.key_weaknesses)}
Overall Quality: {blind_summary.overall_quality}

RUBRIC CRITERIA:
{criteria_info}

For each criterion, predict:
- A numeric score within the valid range
- Your confidence (high/medium/low)
- Brief reasoning

Respond in JSON:
{{
    "predictions": {{
        "Criterion Name": {{
            "score": 8.5,
            "confidence": "medium",
            "reasoning": "..."
        }},
        ...
    }}
}}"""

    response = client.messages.create(
        model=model,
        max_tokens=1500,
        messages=[{"role": "user", "content": prompt}]
    )

    text = response.content[0].text
    if "```json" in text:
        text = text.split("```json")[1].split("```")[0]
    elif "```" in text:
        text = text.split("```")[1].split("```")[0]

    data = json.loads(text)

    predicted_scores = {}
    confidence = {}
    reasoning = {}

    for criterion in rubric.auto_gradable_criteria:
        pred = data["predictions"].get(criterion.name, {})
        predicted_scores[criterion.id] = pred.get("score", criterion.max_points / 2)
        confidence[criterion.id] = pred.get("confidence", "low")
        reasoning[criterion.id] = pred.get("reasoning", "")

    return ScorePrediction(
        content_id=blind_summary.content_id,
        predicted_scores=predicted_scores,
        confidence=confidence,
        reasoning=reasoning,
    )


def compute_prediction_delta(
    prediction: ScorePrediction,
    actual_scores: dict[str, float],
) -> PredictionDeltaReport:
    """
    Compute the delta between predicted and actual scores.

    Positive delta = predicted higher than actual (rubric strict)
    Negative delta = predicted lower than actual (rubric lenient)
    """
    deltas = {}
    for cid, predicted in prediction.predicted_scores.items():
        actual = actual_scores.get(cid, 0)
        deltas[cid] = predicted - actual

    max_delta = max(abs(d) for d in deltas.values()) if deltas else 0
    mean_delta = sum(deltas.values()) / len(deltas) if deltas else 0

    if mean_delta < -2:
        interpretation = "lenient"
    elif mean_delta > 2:
        interpretation = "strict"
    else:
        interpretation = "calibrated"

    return PredictionDeltaReport(
        content_id=prediction.content_id,
        predicted_scores=prediction.predicted_scores,
        actual_scores=actual_scores,
        deltas=deltas,
        max_delta=max_delta,
        mean_delta=mean_delta,
        interpretation=interpretation,
    )
