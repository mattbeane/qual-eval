"""
Score - Apply rubric criteria to content.

Multi-run scoring with adaptive stopping and confidence-weighted aggregation.

Based on Monte Carlo grading patterns from grading-experiment, adapted for
content-agnostic evaluation.
"""

import asyncio
import json
import statistics
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Optional

import anthropic

from ..measurement.rubric import Rubric, RubricCriterion, format_rubric_for_prompt


@dataclass
class ScoringConfig:
    """Configuration for a scoring run."""

    runs_per_criterion: int = 5
    model: str = "claude-3-5-haiku-20241022"
    max_concurrent: int = 20
    temperature: float = 0.5  # Some variance for Monte Carlo

    # Adaptive stopping settings
    adaptive_stopping: bool = True
    min_runs_before_stop: int = 3
    early_stop_agreement: float = 1.0  # 1.0 = unanimous
    early_stop_confidence: str = "high"  # Minimum confidence to consider stopping

    # Content handling
    max_content_chars: int = 12000


@dataclass
class CriterionScore:
    """Score for a single criterion from a single run."""

    criterion_id: str
    criterion_name: str
    run_number: int
    score: float
    max_points: float
    rating_level: str
    confidence: str  # "high", "medium", "low"
    evidence: list[str]
    reasoning: str
    extraction_success: bool = True
    error_message: Optional[str] = None
    latency_ms: int = 0


@dataclass
class AggregatedCriterionScore:
    """Aggregated score for a criterion across multiple runs."""

    criterion_id: str
    criterion_name: str
    score: float  # Final aggregated score
    max_points: float
    rating_level: str  # Most common rating
    confidence: str  # "aggregated" when from multiple runs

    # Statistics
    run_count: int
    mean_score: float
    median_score: float
    std_dev: float
    min_score: float
    max_score: float

    # Consensus
    rating_agreement: float  # Fraction agreeing on rating
    all_ratings: list[str]

    # Flags
    high_variance: bool
    near_boundary: bool
    needs_review: bool

    # Evidence (deduplicated, top items)
    top_evidence: list[str]
    reasoning_summary: str


@dataclass
class ContentScore:
    """Complete scoring result for content."""

    content_id: str
    criterion_scores: list[AggregatedCriterionScore]
    total_score: float
    max_possible: float
    percentage: float

    # Timing
    total_runs: int
    runs_saved_by_adaptive: int
    total_latency_ms: int


@dataclass
class ScoringProgress:
    """Progress tracking for scoring."""

    total_expected_calls: int = 0
    completed_calls: int = 0
    failed_calls: int = 0
    current_criterion: str = ""
    start_time: float = field(default_factory=time.time)

    @property
    def elapsed_seconds(self) -> float:
        return time.time() - self.start_time

    @property
    def calls_per_second(self) -> float:
        if self.elapsed_seconds == 0:
            return 0
        return self.completed_calls / self.elapsed_seconds


class Scorer:
    """Async scoring engine with adaptive stopping."""

    def __init__(self, api_key: Optional[str] = None):
        self.client = anthropic.AsyncAnthropic(api_key=api_key)

    async def score_content(
        self,
        content: str,
        rubric: Rubric,
        content_id: str = "",
        config: Optional[ScoringConfig] = None,
        progress_callback: Optional[Callable[[ScoringProgress], None]] = None,
    ) -> ContentScore:
        """
        Score content against all rubric criteria.

        With adaptive stopping enabled, will stop scoring a criterion early
        if sufficient agreement and confidence is reached.
        """
        if config is None:
            config = ScoringConfig()

        criteria = rubric.auto_gradable_criteria
        max_calls = len(criteria) * config.runs_per_criterion

        progress = ScoringProgress(
            total_expected_calls=max_calls,
            current_criterion="",
        )

        semaphore = asyncio.Semaphore(config.max_concurrent)

        async def score_one_criterion(
            criterion: RubricCriterion,
        ) -> tuple[list[CriterionScore], int]:
            progress.current_criterion = criterion.name
            return await self._score_criterion_adaptive(
                content,
                criterion,
                config,
                semaphore,
                progress,
                progress_callback,
            )

        tasks = [score_one_criterion(c) for c in criteria]
        results_nested = await asyncio.gather(*tasks, return_exceptions=True)

        # Process results
        aggregated_scores = []
        total_runs = 0
        runs_saved = 0
        total_latency = 0

        for i, item in enumerate(results_nested):
            if isinstance(item, Exception):
                print(f"Criterion scoring failed: {item}")
                continue

            scores, saved = item
            criterion = criteria[i]

            total_runs += len(scores)
            runs_saved += saved
            total_latency += sum(s.latency_ms for s in scores)

            # Aggregate this criterion's scores
            agg = self._aggregate_criterion_scores(scores, criterion)
            aggregated_scores.append(agg)

        # Compute totals
        total_score = sum(s.score for s in aggregated_scores)
        max_possible = sum(s.max_points for s in aggregated_scores)
        pct = (total_score / max_possible * 100) if max_possible > 0 else 0

        return ContentScore(
            content_id=content_id,
            criterion_scores=aggregated_scores,
            total_score=round(total_score, 2),
            max_possible=round(max_possible, 2),
            percentage=round(pct, 1),
            total_runs=total_runs,
            runs_saved_by_adaptive=runs_saved,
            total_latency_ms=total_latency,
        )

    async def _score_criterion_adaptive(
        self,
        content: str,
        criterion: RubricCriterion,
        config: ScoringConfig,
        semaphore: asyncio.Semaphore,
        progress: ScoringProgress,
        progress_callback: Optional[Callable[[ScoringProgress], None]] = None,
    ) -> tuple[list[CriterionScore], int]:
        """
        Score a criterion with adaptive stopping.

        Returns (list of scores, runs saved by early stopping).
        """
        results = []
        runs_saved = 0

        for run_num in range(1, config.runs_per_criterion + 1):
            async with semaphore:
                result = await self._score_criterion_single(
                    content, criterion, run_num, config
                )
                results.append(result)

                progress.completed_calls += 1
                if not result.extraction_success:
                    progress.failed_calls += 1

                if progress_callback:
                    progress_callback(progress)

            # Check for early stopping
            if config.adaptive_stopping and len(results) >= config.min_runs_before_stop:
                if self._should_stop_early(results, config):
                    runs_saved = config.runs_per_criterion - len(results)
                    break

        return results, runs_saved

    def _should_stop_early(
        self, results: list[CriterionScore], config: ScoringConfig
    ) -> bool:
        """
        Determine if we should stop sampling early.

        Returns True if:
        1. All successful runs agree on rating level (or agreement >= threshold)
        2. All successful runs have confidence >= required level
        """
        valid_results = [r for r in results if r.extraction_success]

        if len(valid_results) < config.min_runs_before_stop:
            return False

        # Check rating agreement
        ratings = [r.rating_level for r in valid_results]
        unique_ratings = set(ratings)

        if len(unique_ratings) > 1:
            rating_counts = Counter(ratings)
            _, max_count = rating_counts.most_common(1)[0]
            agreement = max_count / len(valid_results)
            if agreement < config.early_stop_agreement:
                return False

        # Check confidence levels
        confidence_order = {"high": 3, "medium": 2, "low": 1}
        required_confidence = confidence_order.get(config.early_stop_confidence, 3)

        for r in valid_results:
            result_confidence = confidence_order.get(r.confidence, 1)
            if result_confidence < required_confidence:
                return False

        return True

    async def _score_criterion_single(
        self,
        content: str,
        criterion: RubricCriterion,
        run_num: int,
        config: ScoringConfig,
    ) -> CriterionScore:
        """Score a single criterion in a single run."""
        start_time = time.time()

        # Build prompt
        levels_text = "\n".join(
            [
                f"  - {level.name} ({level.min_points}-{level.max_points}): {level.description}"
                for level in criterion.rating_levels
            ]
        )

        prompt = f"""Evaluate this content on the following criterion.

CRITERION: {criterion.name}
{criterion.description}

RATING LEVELS:
{levels_text}

{f"EVIDENCE GUIDANCE: {criterion.evidence_guidance}" if criterion.evidence_guidance else ""}

CONTENT:
{content[:config.max_content_chars]}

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

        try:
            response = await self.client.messages.create(
                model=config.model,
                max_tokens=800,
                temperature=config.temperature,
                messages=[{"role": "user", "content": prompt}],
            )

            text = response.content[0].text
            if "```json" in text:
                text = text.split("```json")[1].split("```")[0]
            elif "```" in text:
                text = text.split("```")[1].split("```")[0]

            data = json.loads(text)
            latency = int((time.time() - start_time) * 1000)

            return CriterionScore(
                criterion_id=criterion.id,
                criterion_name=criterion.name,
                run_number=run_num,
                score=data["score"],
                max_points=criterion.max_points,
                rating_level=data["rating_level"],
                confidence=data["confidence"],
                evidence=data["evidence"],
                reasoning=data["reasoning"],
                extraction_success=True,
                latency_ms=latency,
            )

        except json.JSONDecodeError as e:
            return CriterionScore(
                criterion_id=criterion.id,
                criterion_name=criterion.name,
                run_number=run_num,
                score=0,
                max_points=criterion.max_points,
                rating_level="PARSE_ERROR",
                confidence="low",
                evidence=[],
                reasoning="",
                extraction_success=False,
                error_message=f"JSON parse failed: {str(e)}",
                latency_ms=int((time.time() - start_time) * 1000),
            )
        except Exception as e:
            return CriterionScore(
                criterion_id=criterion.id,
                criterion_name=criterion.name,
                run_number=run_num,
                score=0,
                max_points=criterion.max_points,
                rating_level="ERROR",
                confidence="low",
                evidence=[],
                reasoning="",
                extraction_success=False,
                error_message=f"API call failed: {str(e)}",
                latency_ms=int((time.time() - start_time) * 1000),
            )

    def _aggregate_criterion_scores(
        self, scores: list[CriterionScore], criterion: RubricCriterion
    ) -> AggregatedCriterionScore:
        """Aggregate multiple runs into a single criterion score."""
        valid_scores = [s for s in scores if s.extraction_success]

        if not valid_scores:
            return AggregatedCriterionScore(
                criterion_id=criterion.id,
                criterion_name=criterion.name,
                score=0,
                max_points=criterion.max_points,
                rating_level="ERROR",
                confidence="none",
                run_count=len(scores),
                mean_score=0,
                median_score=0,
                std_dev=0,
                min_score=0,
                max_score=0,
                rating_agreement=0,
                all_ratings=[],
                high_variance=False,
                near_boundary=False,
                needs_review=True,
                top_evidence=[],
                reasoning_summary="All runs failed",
            )

        # Confidence-weighted median
        weights = {"high": 1.0, "medium": 0.6, "low": 0.3}
        weighted_scores = []
        for s in valid_scores:
            w = weights.get(s.confidence, 0.5)
            weighted_scores.extend([s.score] * int(w * 10))

        raw_scores = [s.score for s in valid_scores]
        final_score = statistics.median(weighted_scores) if weighted_scores else statistics.median(raw_scores)
        mean_score = statistics.mean(raw_scores)
        std_dev = statistics.stdev(raw_scores) if len(raw_scores) > 1 else 0

        # Rating consensus
        all_ratings = [s.rating_level for s in valid_scores]
        rating_counts = Counter(all_ratings)
        most_common_rating, max_count = rating_counts.most_common(1)[0]
        rating_agreement = max_count / len(valid_scores)

        # Flags
        high_variance = std_dev > 0.15 * criterion.max_points
        near_boundary = criterion.is_near_boundary(final_score)
        needs_review = high_variance or near_boundary or rating_agreement < 1.0

        # Aggregate evidence
        all_evidence = []
        for s in valid_scores:
            all_evidence.extend(s.evidence)
        evidence_counts = Counter(all_evidence)
        top_evidence = [e for e, _ in evidence_counts.most_common(3)]

        return AggregatedCriterionScore(
            criterion_id=criterion.id,
            criterion_name=criterion.name,
            score=round(final_score, 2),
            max_points=criterion.max_points,
            rating_level=most_common_rating,
            confidence="aggregated",
            run_count=len(scores),
            mean_score=round(mean_score, 2),
            median_score=round(statistics.median(raw_scores), 2),
            std_dev=round(std_dev, 2),
            min_score=min(raw_scores),
            max_score=max(raw_scores),
            rating_agreement=round(rating_agreement, 2),
            all_ratings=all_ratings,
            high_variance=high_variance,
            near_boundary=near_boundary,
            needs_review=needs_review,
            top_evidence=top_evidence,
            reasoning_summary=f"Aggregated from {len(valid_scores)} runs",
        )


# Convenience functions for simpler use cases


async def score_content(
    content: str,
    rubric: Rubric,
    content_id: str = "",
    config: Optional[ScoringConfig] = None,
    api_key: Optional[str] = None,
) -> ContentScore:
    """Score content against a rubric (convenience function)."""
    scorer = Scorer(api_key=api_key)
    return await scorer.score_content(content, rubric, content_id, config)


async def score_content_simple(
    content: str,
    rubric: Rubric,
    content_id: str = "",
    model: str = "claude-3-5-haiku-20241022",
    num_runs: int = 1,
) -> ContentScore:
    """
    Simple scoring with minimal configuration.

    For quick use when you don't need adaptive stopping or detailed config.
    """
    config = ScoringConfig(
        runs_per_criterion=num_runs,
        model=model,
        adaptive_stopping=False,
    )
    return await score_content(content, rubric, content_id, config)
