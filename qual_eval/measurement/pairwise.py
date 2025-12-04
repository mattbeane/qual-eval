"""
Pairwise Comparison - Direct A vs B quality judgments.

Pairwise comparisons are often more reliable than absolute scoring because
humans (and LLMs) are better at relative judgments than calibrated absolute ones.
"""

import json
from dataclasses import dataclass
from typing import Optional

import anthropic


@dataclass
class PairwiseComparison:
    """Result of comparing two pieces of content."""

    content_a_id: str
    content_b_id: str
    criterion: str  # What dimension we're comparing on
    winner: str  # "a", "b", or "tie"
    confidence: str  # "high", "medium", "low"
    reasoning: str

    def to_dict(self) -> dict:
        return {
            "content_a_id": self.content_a_id,
            "content_b_id": self.content_b_id,
            "criterion": self.criterion,
            "winner": self.winner,
            "confidence": self.confidence,
            "reasoning": self.reasoning,
        }


async def compare_pair(
    content_a: str,
    content_b: str,
    criterion: str,
    criterion_description: str = "",
    content_a_id: str = "a",
    content_b_id: str = "b",
    model: str = "claude-sonnet-4-20250514",
    max_content_chars: int = 6000,
) -> PairwiseComparison:
    """
    Compare two pieces of content on a single criterion.

    Args:
        content_a: First piece of content
        content_b: Second piece of content
        criterion: Name of the quality dimension to compare
        criterion_description: Optional detailed description of the criterion
        content_a_id: Identifier for content A
        content_b_id: Identifier for content B
        model: The Claude model to use
        max_content_chars: Maximum characters per content piece

    Returns:
        PairwiseComparison with winner, confidence, and reasoning
    """
    client = anthropic.Anthropic()

    desc = f"\n{criterion_description}" if criterion_description else ""

    prompt = f"""Compare these two pieces of content on the following criterion:

CRITERION: {criterion}{desc}

=== CONTENT A ===
{content_a[:max_content_chars]}

=== CONTENT B ===
{content_b[:max_content_chars]}

Which content better demonstrates this criterion?

Respond in JSON:
{{
    "winner": "a" or "b" or "tie",
    "confidence": "high" or "medium" or "low",
    "reasoning": "brief explanation"
}}"""

    response = client.messages.create(
        model=model,
        max_tokens=500,
        messages=[{"role": "user", "content": prompt}]
    )

    text = response.content[0].text
    if "```json" in text:
        text = text.split("```json")[1].split("```")[0]
    elif "```" in text:
        text = text.split("```")[1].split("```")[0]

    data = json.loads(text)

    return PairwiseComparison(
        content_a_id=content_a_id,
        content_b_id=content_b_id,
        criterion=criterion,
        winner=data["winner"],
        confidence=data["confidence"],
        reasoning=data["reasoning"],
    )


async def run_tournament(
    contents: list[tuple[str, str]],  # [(content_id, content), ...]
    criterion: str,
    criterion_description: str = "",
    sample_fraction: float = 0.3,
    model: str = "claude-sonnet-4-20250514",
) -> list[PairwiseComparison]:
    """
    Run pairwise comparisons across a set of contents.

    For efficiency, samples a fraction of all possible pairs.

    Args:
        contents: List of (content_id, content_text) tuples
        criterion: The quality dimension to compare on
        criterion_description: Optional description
        sample_fraction: Fraction of pairs to sample (0.3 = 30%)
        model: The Claude model to use

    Returns:
        List of PairwiseComparison results
    """
    import random

    n = len(contents)
    all_pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]

    # Sample pairs
    n_samples = max(n, int(len(all_pairs) * sample_fraction))
    sampled_pairs = random.sample(all_pairs, min(n_samples, len(all_pairs)))

    comparisons = []
    for i, j in sampled_pairs:
        comp = await compare_pair(
            content_a=contents[i][1],
            content_b=contents[j][1],
            criterion=criterion,
            criterion_description=criterion_description,
            content_a_id=contents[i][0],
            content_b_id=contents[j][0],
            model=model,
        )
        comparisons.append(comp)

    return comparisons
