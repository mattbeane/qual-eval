"""
Bradley-Terry Model - Derive ordinal rankings from pairwise comparisons.

The Bradley-Terry model assumes P(i beats j) = p_i / (p_i + p_j)
where p_i is the "strength" of item i.

This is more robust than simple win counting because it accounts for
the transitivity of comparisons and handles incomplete tournament data.
"""

from dataclasses import dataclass

from .pairwise import PairwiseComparison


@dataclass
class BradleyTerryRanking:
    """Bradley-Terry derived rankings for a criterion."""

    criterion: str
    rankings: list[tuple[str, float]]  # [(content_id, strength), ...] sorted desc

    def to_dict(self) -> dict:
        return {
            "criterion": self.criterion,
            "rankings": [{"id": r[0], "strength": r[1]} for r in self.rankings],
        }

    def get_rank(self, content_id: str) -> int:
        """Get 1-indexed rank for a content_id."""
        for i, (cid, _) in enumerate(self.rankings):
            if cid == content_id:
                return i + 1
        return -1

    def get_strength(self, content_id: str) -> float:
        """Get strength score for a content_id."""
        for cid, strength in self.rankings:
            if cid == content_id:
                return strength
        return 0.0


# Confidence weights for aggregation
CONFIDENCE_WEIGHTS = {
    "high": 1.0,
    "medium": 0.7,
    "low": 0.4,
}


def compute_rankings(
    comparisons: list[PairwiseComparison],
    content_ids: list[str],
    max_iterations: int = 100,
    tolerance: float = 1e-6,
) -> BradleyTerryRanking:
    """
    Compute Bradley-Terry strength parameters from pairwise comparisons.

    Uses iterative MLE (MM algorithm) to estimate relative strengths.

    Args:
        comparisons: List of pairwise comparison results
        content_ids: List of all content IDs being ranked
        max_iterations: Maximum iterations for convergence
        tolerance: Convergence threshold

    Returns:
        BradleyTerryRanking with sorted rankings by strength
    """
    n = len(content_ids)
    id_to_idx = {cid: i for i, cid in enumerate(content_ids)}

    # Count wins for each pair, weighted by confidence
    wins = [[0.0] * n for _ in range(n)]

    for comp in comparisons:
        i = id_to_idx.get(comp.content_a_id)
        j = id_to_idx.get(comp.content_b_id)
        if i is None or j is None:
            continue

        weight = CONFIDENCE_WEIGHTS.get(comp.confidence, 0.5)

        if comp.winner == "a":
            wins[i][j] += weight
        elif comp.winner == "b":
            wins[j][i] += weight
        else:  # tie
            wins[i][j] += weight * 0.5
            wins[j][i] += weight * 0.5

    # Initialize strengths uniformly
    p = [1.0] * n

    # Iterative MLE (MM algorithm for Bradley-Terry)
    for _ in range(max_iterations):
        p_old = p.copy()

        for i in range(n):
            numerator = sum(wins[i][j] for j in range(n) if j != i)
            denominator = sum(
                (wins[i][j] + wins[j][i]) / (p_old[i] + p_old[j])
                for j in range(n)
                if j != i and (wins[i][j] + wins[j][i]) > 0
            )

            if denominator > 0:
                p[i] = numerator / denominator
            else:
                p[i] = 1.0

        # Normalize
        total = sum(p)
        p = [x / total * n for x in p]

        # Check convergence
        if max(abs(p[i] - p_old[i]) for i in range(n)) < tolerance:
            break

    # Return sorted rankings
    rankings = [(content_ids[i], p[i]) for i in range(n)]
    rankings.sort(key=lambda x: x[1], reverse=True)

    criterion = comparisons[0].criterion if comparisons else "unknown"

    return BradleyTerryRanking(criterion=criterion, rankings=rankings)


def detect_ranking_anomalies(
    rankings: BradleyTerryRanking,
    scores: dict[str, float],
    threshold: float = 2.0,
) -> list[dict]:
    """
    Detect cases where rubric scores violate ordinal rankings.

    This happens when content A scores higher than B on the rubric,
    but B ranks higher than A in Bradley-Terry comparisons.

    Args:
        rankings: Bradley-Terry rankings
        scores: Dict mapping content_id to rubric score
        threshold: Minimum strength ratio to flag as anomaly

    Returns:
        List of anomaly dicts with details
    """
    anomalies = []

    for i, (id_a, strength_a) in enumerate(rankings.rankings):
        for id_b, strength_b in rankings.rankings[i + 1:]:
            score_a = scores.get(id_a, 0)
            score_b = scores.get(id_b, 0)

            # A has higher BT strength but lower rubric score
            if strength_a > strength_b * threshold and score_a < score_b:
                anomalies.append({
                    "higher_quality_id": id_a,
                    "lower_quality_id": id_b,
                    "bt_strength_ratio": strength_a / max(strength_b, 0.001),
                    "score_higher": score_b,
                    "score_lower": score_a,
                    "issue": "BT ranking contradicts rubric scores",
                })

    return anomalies
