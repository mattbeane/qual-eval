"""
Qualitative Feedback - Strengths, growth areas, recommendations.

Generate rich feedback that goes beyond scores.
"""

import json
from dataclasses import dataclass
from typing import Optional

import anthropic

from ..discovery.blind_summary import BlindSummary
from ..evaluation.score import ContentScore
from ..measurement.bradley_terry import BradleyTerryRanking


@dataclass
class Feedback:
    """Qualitative feedback for content."""

    content_id: str
    summary: str
    strengths: list[str]
    areas_for_growth: list[str]
    specific_recommendations: list[str]
    comparative_insight: Optional[str] = None  # If ranking data available


async def generate_feedback(
    content: str,
    content_id: str = "",
    blind_summary: Optional[BlindSummary] = None,
    content_score: Optional[ContentScore] = None,
    ranking: Optional[BradleyTerryRanking] = None,
    context_description: str = "",
    model: str = "claude-sonnet-4-20250514",
) -> Feedback:
    """
    Generate rich qualitative feedback.

    Can incorporate:
    - Blind summary insights (rubric-free quality assessment)
    - Rubric scores (if available)
    - Bradley-Terry rankings (if available)

    Args:
        content: The content being evaluated
        content_id: Identifier for the content
        blind_summary: Optional blind assessment
        content_score: Optional rubric scores
        ranking: Optional comparative ranking
        context_description: What kind of content this is
        model: Claude model to use

    Returns:
        Feedback with strengths, growth areas, and recommendations
    """
    client = anthropic.Anthropic()

    # Build context from available data
    context_parts = []

    if context_description:
        context_parts.append(f"Context: {context_description}")

    if blind_summary:
        context_parts.append(f"""
Blind Assessment (rubric-free):
- Overall quality: {blind_summary.overall_quality}
- Strengths: {', '.join(blind_summary.key_strengths)}
- Weaknesses: {', '.join(blind_summary.key_weaknesses)}
""")

    if content_score:
        score_lines = [
            f"- {cs.criterion_name}: {cs.score}/{cs.max_points} ({cs.rating_level})"
            for cs in content_score.criterion_scores
        ]
        context_parts.append(f"""
Rubric Scores:
{chr(10).join(score_lines)}
Total: {content_score.total_score}/{content_score.max_possible} ({content_score.percentage}%)
""")

    if ranking:
        rank = ranking.get_rank(content_id)
        strength = ranking.get_strength(content_id)
        context_parts.append(f"""
Comparative Ranking on '{ranking.criterion}':
- Rank: {rank} of {len(ranking.rankings)}
- Relative strength: {strength:.2f}
""")

    context_text = "\n".join(context_parts)

    prompt = f"""Generate constructive feedback for this content.

{context_text}

CONTENT (excerpt):
{content[:8000]}

Provide:
1. A brief summary (1-2 sentences) of what this content demonstrates
2. 2-3 specific strengths, citing evidence
3. 2-3 specific areas for growth, with actionable suggestions
4. 1-2 concrete recommendations for improvement

Be specific, constructive, and professional. Focus on helping the creator improve.

Respond in JSON:
{{
    "summary": "...",
    "strengths": ["...", "..."],
    "areas_for_growth": ["...", "..."],
    "recommendations": ["...", "..."]
}}"""

    response = client.messages.create(
        model=model,
        max_tokens=1000,
        messages=[{"role": "user", "content": prompt}]
    )

    text = response.content[0].text
    if "```json" in text:
        text = text.split("```json")[1].split("```")[0]
    elif "```" in text:
        text = text.split("```")[1].split("```")[0]

    data = json.loads(text)

    # Add comparative insight if ranking available
    comparative = None
    if ranking:
        rank = ranking.get_rank(content_id)
        total = len(ranking.rankings)
        if rank <= total * 0.2:
            comparative = f"This ranks in the top 20% on {ranking.criterion}."
        elif rank <= total * 0.5:
            comparative = f"This ranks in the upper half on {ranking.criterion}."
        else:
            comparative = f"There's room to improve relative to peers on {ranking.criterion}."

    return Feedback(
        content_id=content_id,
        summary=data["summary"],
        strengths=data["strengths"],
        areas_for_growth=data["areas_for_growth"],
        specific_recommendations=data["recommendations"],
        comparative_insight=comparative,
    )
