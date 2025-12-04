"""
Rank - Produce ordinal rankings via pairwise comparisons.

Ranking is often more reliable than absolute scoring because
it sidesteps calibration issues.
"""

from ..measurement.pairwise import run_tournament
from ..measurement.bradley_terry import BradleyTerryRanking, compute_rankings


async def rank_corpus(
    contents: list[tuple[str, str]],  # [(content_id, content_text), ...]
    criterion: str,
    criterion_description: str = "",
    sample_fraction: float = 0.3,
    model: str = "claude-sonnet-4-20250514",
) -> BradleyTerryRanking:
    """
    Rank a corpus of content using pairwise comparisons + Bradley-Terry.

    Args:
        contents: List of (content_id, content_text) tuples
        criterion: The quality dimension to rank on
        criterion_description: Optional detailed description
        sample_fraction: Fraction of pairs to compare (for efficiency)
        model: Claude model to use

    Returns:
        BradleyTerryRanking with ordinal rankings
    """
    comparisons = await run_tournament(
        contents=contents,
        criterion=criterion,
        criterion_description=criterion_description,
        sample_fraction=sample_fraction,
        model=model,
    )

    content_ids = [c[0] for c in contents]

    return compute_rankings(comparisons, content_ids)
