"""
Ceiling Detection - Find score compression at top of scale.

Ceiling effects occur when the rubric cannot distinguish quality
differences because everyone scores at or near the maximum.
"""

import statistics
from dataclasses import dataclass
from typing import Optional

from ..measurement.rubric import Rubric


@dataclass
class CriterionCeiling:
    """Ceiling effect analysis for a single criterion."""

    criterion_id: str
    criterion_name: str
    max_points: float
    mean_score: float
    mean_percentage: float
    at_ceiling_count: int
    at_ceiling_pct: float
    near_ceiling_count: int  # within 90% of max
    near_ceiling_pct: float
    severity: str  # "severe", "high", "moderate", "low"


@dataclass
class CeilingEffectReport:
    """Report on ceiling effects across all criteria."""

    criteria_reports: list[CriterionCeiling]
    overall_severity: str
    recommendations: list[str]


def detect_ceiling_effects(
    scores: dict[str, list[float]],  # criterion_id -> list of scores
    rubric: Rubric,
    near_ceiling_threshold: float = 0.90,
) -> CeilingEffectReport:
    """
    Detect ceiling effects in score distributions.

    Args:
        scores: Dict mapping criterion_id to list of scores
        rubric: The rubric being used
        near_ceiling_threshold: Percentage of max to consider "near ceiling"

    Returns:
        CeilingEffectReport with per-criterion analysis
    """
    criteria_reports = []

    for criterion in rubric.auto_gradable_criteria:
        criterion_scores = scores.get(criterion.id, [])
        if not criterion_scores:
            continue

        n = len(criterion_scores)
        mean_score = statistics.mean(criterion_scores)
        mean_pct = mean_score / criterion.max_points

        ceiling_threshold = criterion.max_points
        near_threshold = criterion.max_points * near_ceiling_threshold

        at_ceiling = sum(1 for s in criterion_scores if s >= ceiling_threshold)
        near_ceiling = sum(1 for s in criterion_scores if s >= near_threshold)

        at_ceiling_pct = at_ceiling / n if n > 0 else 0
        near_ceiling_pct = near_ceiling / n if n > 0 else 0

        # Determine severity
        if near_ceiling_pct >= 0.90:
            severity = "severe"
        elif near_ceiling_pct >= 0.75:
            severity = "high"
        elif near_ceiling_pct >= 0.50:
            severity = "moderate"
        else:
            severity = "low"

        criteria_reports.append(CriterionCeiling(
            criterion_id=criterion.id,
            criterion_name=criterion.name,
            max_points=criterion.max_points,
            mean_score=round(mean_score, 2),
            mean_percentage=round(mean_pct * 100, 1),
            at_ceiling_count=at_ceiling,
            at_ceiling_pct=round(at_ceiling_pct * 100, 1),
            near_ceiling_count=near_ceiling,
            near_ceiling_pct=round(near_ceiling_pct * 100, 1),
            severity=severity,
        ))

    # Overall severity
    severe_count = sum(1 for r in criteria_reports if r.severity == "severe")
    high_count = sum(1 for r in criteria_reports if r.severity == "high")

    if severe_count >= len(criteria_reports) // 2:
        overall_severity = "severe"
    elif severe_count + high_count >= len(criteria_reports) // 2:
        overall_severity = "high"
    elif high_count >= 1:
        overall_severity = "moderate"
    else:
        overall_severity = "low"

    # Recommendations
    recommendations = []
    if overall_severity in ["severe", "high"]:
        recommendations.append(
            "Consider raising the threshold for 'Excellent' rating"
        )
        recommendations.append(
            "Add an 'Outstanding' tier to differentiate top performers"
        )
        recommendations.append(
            "Use Bradley-Terry comparisons to rank within ceiling"
        )

    severe_criteria = [r for r in criteria_reports if r.severity == "severe"]
    for r in severe_criteria:
        recommendations.append(
            f"Criterion '{r.criterion_name}' has {r.near_ceiling_pct}% near ceiling - "
            f"review rating level descriptions"
        )

    return CeilingEffectReport(
        criteria_reports=criteria_reports,
        overall_severity=overall_severity,
        recommendations=recommendations,
    )
