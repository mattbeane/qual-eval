"""
Coverage Gaps - What quality dimensions is the rubric missing?

By comparing themes identified in blind summaries to rubric criteria,
we can discover quality dimensions that matter but aren't being scored.
"""

from collections import Counter
from dataclasses import dataclass

from ..discovery.blind_summary import BlindSummary
from ..measurement.rubric import Rubric


@dataclass
class CoverageGapReport:
    """Report on themes the rubric doesn't capture."""

    uncaptured_themes: list[tuple[str, int]]  # (theme, frequency)
    rubric_themes: list[str]  # themes the rubric does capture
    coverage_score: float  # 0-1, how much blind themes overlap with rubric
    suggested_criteria: list[str]


def compute_theme_alignment(
    blind_summary: BlindSummary,
    rubric: Rubric,
) -> tuple[float, list[str]]:
    """
    Compare blind summary themes to rubric criteria.

    Returns (alignment_score, missing_themes).
    """
    # Extract themes from blind summary
    blind_themes = set(
        [s.lower() for s in blind_summary.key_strengths] +
        [w.lower() for w in blind_summary.key_weaknesses]
    )

    # Get rubric text to check against
    rubric_text = " ".join([
        c.name.lower() + " " + c.description.lower()
        for c in rubric.criteria
    ])

    matched = 0
    missing = []

    for theme in blind_themes:
        # Simple keyword matching
        theme_words = theme.split()[:3]
        if any(word in rubric_text for word in theme_words if len(word) > 4):
            matched += 1
        else:
            missing.append(theme)

    alignment = matched / len(blind_themes) if blind_themes else 1.0
    return alignment, missing


def analyze_coverage_gaps(
    blind_summaries: list[BlindSummary],
    rubric: Rubric,
    min_frequency: int = 2,
) -> CoverageGapReport:
    """
    Analyze multiple blind summaries to find systematic rubric gaps.

    Args:
        blind_summaries: List of blind summaries from corpus
        rubric: The rubric being analyzed
        min_frequency: Minimum times a theme must appear to be reported

    Returns:
        CoverageGapReport with uncaptured themes and suggestions
    """
    all_missing = []
    alignment_scores = []

    for summary in blind_summaries:
        alignment, missing = compute_theme_alignment(summary, rubric)
        alignment_scores.append(alignment)
        all_missing.extend(missing)

    # Count theme frequencies
    theme_counts = Counter(all_missing)
    frequent_missing = [
        (theme, count) for theme, count in theme_counts.most_common(10)
        if count >= min_frequency
    ]

    # Extract rubric themes
    rubric_themes = [c.name for c in rubric.criteria]

    # Overall coverage
    avg_alignment = sum(alignment_scores) / len(alignment_scores) if alignment_scores else 1.0

    # Generate suggestions
    suggestions = []
    for theme, count in frequent_missing[:5]:
        suggestions.append(
            f"Consider adding criterion for: '{theme[:50]}...' "
            f"(appeared in {count} submissions)"
        )

    return CoverageGapReport(
        uncaptured_themes=frequent_missing,
        rubric_themes=rubric_themes,
        coverage_score=round(avg_alignment, 2),
        suggested_criteria=suggestions,
    )
