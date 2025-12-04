"""
Blind Summary - Assess content quality without any predefined rubric.

This is the foundation of rubric-free evaluation. By assessing content
"blind" (without seeing criteria), we get an unbiased view of what
quality dimensions actually matter in the content itself.
"""

import json
from dataclasses import dataclass
from typing import Optional

import anthropic


@dataclass
class BlindSummary:
    """Summary generated without seeing any rubric or scoring criteria."""

    content_id: str
    summary: str
    key_strengths: list[str]
    key_weaknesses: list[str]
    overall_quality: str  # "excellent", "good", "adequate", "poor"

    def to_dict(self) -> dict:
        return {
            "content_id": self.content_id,
            "summary": self.summary,
            "key_strengths": self.key_strengths,
            "key_weaknesses": self.key_weaknesses,
            "overall_quality": self.overall_quality,
        }


async def generate_blind_summary(
    content: str,
    content_id: str = "",
    context_description: str = "",
    model: str = "claude-sonnet-4-20250514",
    max_content_chars: int = 12000,
) -> BlindSummary:
    """
    Generate a quality assessment without showing any rubric.

    This provides an unbiased assessment of what the content demonstrates,
    independent of any predefined criteria. The strengths and weaknesses
    identified here often reveal quality dimensions that formal rubrics miss.

    Args:
        content: The text content to evaluate
        content_id: Optional identifier for the content
        context_description: Optional context about what this content is
        model: The Claude model to use
        max_content_chars: Maximum characters of content to include

    Returns:
        BlindSummary with strengths, weaknesses, and overall quality
    """
    client = anthropic.Anthropic()

    context_line = f"Context: {context_description}\n\n" if context_description else ""

    prompt = f"""You are evaluating content quality. You have NOT been shown any rubric or scoring criteria.

{context_line}Based solely on the content below, provide:

1. A 2-3 sentence summary of what this content demonstrates
2. List 2-4 key strengths you observe
3. List 2-4 key weaknesses or areas for improvement
4. An overall quality assessment: "excellent", "good", "adequate", or "poor"

Be specific and cite evidence from the content.

CONTENT:
{content[:max_content_chars]}

Respond in JSON format:
{{
    "summary": "...",
    "key_strengths": ["...", "..."],
    "key_weaknesses": ["...", "..."],
    "overall_quality": "good"
}}"""

    response = client.messages.create(
        model=model,
        max_tokens=1000,
        messages=[{"role": "user", "content": prompt}]
    )

    # Parse JSON response
    text = response.content[0].text
    if "```json" in text:
        text = text.split("```json")[1].split("```")[0]
    elif "```" in text:
        text = text.split("```")[1].split("```")[0]

    data = json.loads(text)

    return BlindSummary(
        content_id=content_id,
        summary=data["summary"],
        key_strengths=data["key_strengths"],
        key_weaknesses=data["key_weaknesses"],
        overall_quality=data["overall_quality"],
    )


def extract_themes(summaries: list[BlindSummary]) -> dict[str, int]:
    """
    Extract recurring themes from multiple blind summaries.

    Useful for discovering what quality dimensions appear across a corpus.

    Args:
        summaries: List of BlindSummary objects

    Returns:
        Dict mapping theme keywords to frequency counts
    """
    from collections import Counter

    all_themes = []
    for summary in summaries:
        # Extract key phrases from strengths and weaknesses
        for strength in summary.key_strengths:
            # Simple extraction - first few significant words
            words = [w.lower() for w in strength.split()[:5] if len(w) > 4]
            all_themes.extend(words)
        for weakness in summary.key_weaknesses:
            words = [w.lower() for w in weakness.split()[:5] if len(w) > 4]
            all_themes.extend(words)

    return dict(Counter(all_themes).most_common(20))
