"""
Quantitative Feedback - Scores, distributions, statistics.
"""

import statistics
from dataclasses import dataclass

from ..evaluation.score import ContentScore


@dataclass
class ScoreReport:
    """Statistical summary of scores."""

    n_items: int
    total_mean: float
    total_std: float
    total_min: float
    total_max: float
    criterion_stats: dict[str, dict]  # criterion_id -> stats dict
    rating_distribution: dict[str, dict[str, int]]  # criterion -> rating -> count


def generate_score_report(scores: list[ContentScore]) -> ScoreReport:
    """
    Generate statistical summary from multiple content scores.

    Args:
        scores: List of ContentScore objects

    Returns:
        ScoreReport with aggregate statistics
    """
    if not scores:
        return ScoreReport(
            n_items=0,
            total_mean=0,
            total_std=0,
            total_min=0,
            total_max=0,
            criterion_stats={},
            rating_distribution={},
        )

    totals = [s.total_score for s in scores]

    # Per-criterion stats
    criterion_stats = {}
    rating_distribution = {}

    # Collect scores by criterion
    criterion_scores: dict[str, list[float]] = {}
    criterion_ratings: dict[str, list[str]] = {}

    for score in scores:
        for cs in score.criterion_scores:
            if cs.criterion_id not in criterion_scores:
                criterion_scores[cs.criterion_id] = []
                criterion_ratings[cs.criterion_id] = []
            criterion_scores[cs.criterion_id].append(cs.score)
            criterion_ratings[cs.criterion_id].append(cs.rating_level)

    for cid, cscores in criterion_scores.items():
        criterion_stats[cid] = {
            "mean": round(statistics.mean(cscores), 2),
            "std": round(statistics.stdev(cscores), 2) if len(cscores) > 1 else 0,
            "min": round(min(cscores), 2),
            "max": round(max(cscores), 2),
        }

    for cid, ratings in criterion_ratings.items():
        from collections import Counter
        rating_distribution[cid] = dict(Counter(ratings))

    return ScoreReport(
        n_items=len(scores),
        total_mean=round(statistics.mean(totals), 2),
        total_std=round(statistics.stdev(totals), 2) if len(totals) > 1 else 0,
        total_min=round(min(totals), 2),
        total_max=round(max(totals), 2),
        criterion_stats=criterion_stats,
        rating_distribution=rating_distribution,
    )
