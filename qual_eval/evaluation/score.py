"""
Score - Apply rubric criteria to content.

Multi-run scoring with confidence weighting for reliability.
"""

import json
import statistics
from dataclasses import dataclass
from typing import Optional

import anthropic

from ..measurement.rubric import Rubric, RubricCriterion


@dataclass
class CriterionScore:
    """Score for a single criterion."""

    criterion_id: str
    criterion_name: str
    score: float
    max_points: float
    rating_level: str
    confidence: str  # "high", "medium", "low"
    evidence: list[str]
    reasoning: str


@dataclass
class ContentScore:
    """Complete scoring result for content."""

    content_id: str
    criterion_scores: list[CriterionScore]
    total_score: float
    max_possible: float
    percentage: float


async def score_criterion(
    content: str,
    criterion: RubricCriterion,
    content_id: str = "",
    model: str = "claude-sonnet-4-20250514",
    max_content_chars: int = 12000,
) -> CriterionScore:
    """Score content on a single criterion."""
    client = anthropic.Anthropic()

    levels_text = "\n".join([
        f"  - {level.name} ({level.min_points}-{level.max_points}): {level.description}"
        for level in criterion.rating_levels
    ])

    prompt = f"""Evaluate this content on the following criterion.

CRITERION: {criterion.name}
{criterion.description}

RATING LEVELS:
{levels_text}

{f"EVIDENCE GUIDANCE: {criterion.evidence_guidance}" if criterion.evidence_guidance else ""}

CONTENT:
{content[:max_content_chars]}

Provide:
1. A specific score within the appropriate rating level range
2. The rating level name
3. Your confidence (high/medium/low)
4. 2-3 specific pieces of evidence from the content
5. Brief reasoning for the score

Respond in JSON:
{{
    "score": 8.5,
    "rating_level": "Good",
    "confidence": "high",
    "evidence": ["quote or reference 1", "quote or reference 2"],
    "reasoning": "..."
}}"""

    response = client.messages.create(
        model=model,
        max_tokens=800,
        messages=[{"role": "user", "content": prompt}]
    )

    text = response.content[0].text
    if "```json" in text:
        text = text.split("```json")[1].split("```")[0]
    elif "```" in text:
        text = text.split("```")[1].split("```")[0]

    data = json.loads(text)

    return CriterionScore(
        criterion_id=criterion.id,
        criterion_name=criterion.name,
        score=data["score"],
        max_points=criterion.max_points,
        rating_level=data["rating_level"],
        confidence=data["confidence"],
        evidence=data["evidence"],
        reasoning=data["reasoning"],
    )


async def score_content(
    content: str,
    rubric: Rubric,
    content_id: str = "",
    model: str = "claude-sonnet-4-20250514",
    num_runs: int = 1,
) -> ContentScore:
    """
    Score content against all rubric criteria.

    Args:
        content: The text content to score
        rubric: The rubric to apply
        content_id: Optional identifier
        model: Claude model to use
        num_runs: Number of scoring runs (>1 enables aggregation)

    Returns:
        ContentScore with all criterion scores and totals
    """
    criterion_scores = []

    for criterion in rubric.auto_gradable_criteria:
        if num_runs == 1:
            score = await score_criterion(
                content=content,
                criterion=criterion,
                content_id=content_id,
                model=model,
            )
            criterion_scores.append(score)
        else:
            # Multi-run with aggregation
            run_scores = []
            for _ in range(num_runs):
                score = await score_criterion(
                    content=content,
                    criterion=criterion,
                    content_id=content_id,
                    model=model,
                )
                run_scores.append(score)

            # Confidence-weighted aggregation
            weights = {"high": 1.0, "medium": 0.6, "low": 0.3}
            weighted_scores = []
            for s in run_scores:
                w = weights.get(s.confidence, 0.5)
                weighted_scores.extend([s.score] * int(w * 10))

            final_score = statistics.median(weighted_scores) if weighted_scores else run_scores[0].score

            # Use most common rating level
            from collections import Counter
            rating_counts = Counter(s.rating_level for s in run_scores)
            final_rating = rating_counts.most_common(1)[0][0]

            # Aggregate evidence
            all_evidence = []
            for s in run_scores:
                all_evidence.extend(s.evidence)
            evidence_counts = Counter(all_evidence)
            top_evidence = [e for e, _ in evidence_counts.most_common(3)]

            criterion_scores.append(CriterionScore(
                criterion_id=criterion.id,
                criterion_name=criterion.name,
                score=round(final_score, 2),
                max_points=criterion.max_points,
                rating_level=final_rating,
                confidence="aggregated",
                evidence=top_evidence,
                reasoning=f"Aggregated from {num_runs} runs",
            ))

    total = sum(s.score for s in criterion_scores)
    max_possible = sum(s.max_points for s in criterion_scores)
    pct = (total / max_possible * 100) if max_possible > 0 else 0

    return ContentScore(
        content_id=content_id,
        criterion_scores=criterion_scores,
        total_score=round(total, 2),
        max_possible=round(max_possible, 2),
        percentage=round(pct, 1),
    )
