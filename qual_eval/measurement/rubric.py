"""
Rubric Definition - Formal criteria with rating levels and point ranges.

Rubrics are optional in qual-eval. You can evaluate content without one,
but when you want structured scoring, this module provides the scaffolding.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class RatingLevel:
    """A single level within a criterion (e.g., "Excellent", "Good")."""

    name: str
    min_points: float
    max_points: float
    description: str


@dataclass
class RubricCriterion:
    """A single criterion in a rubric."""

    id: str
    name: str
    max_points: float
    description: str
    rating_levels: list[RatingLevel]
    evidence_guidance: str = ""
    skip_auto_grade: bool = False

    def get_rating_for_score(self, score: float) -> str:
        """Determine rating level name for a given score."""
        for level in self.rating_levels:
            if level.min_points <= score <= level.max_points:
                return level.name
        return self.rating_levels[-1].name if self.rating_levels else "Unknown"

    def get_boundaries(self) -> list[float]:
        """Get all boundary points between rating levels."""
        boundaries = set()
        for level in self.rating_levels:
            boundaries.add(level.min_points)
            boundaries.add(level.max_points)
        return sorted(boundaries)

    def is_near_boundary(self, score: float, threshold: float = 0.1) -> bool:
        """Check if score is near a rating level boundary."""
        boundaries = self.get_boundaries()
        # Exclude min and max (0 and max_points)
        internal_boundaries = [b for b in boundaries if 0 < b < self.max_points]
        for boundary in internal_boundaries:
            if abs(score - boundary) <= threshold * self.max_points:
                return True
        return False


@dataclass
class Rubric:
    """A complete rubric with multiple criteria."""

    id: str
    name: str
    total_points: float
    criteria: list[RubricCriterion]
    assignment_type: str = ""  # For grouping/filtering rubrics
    is_team_assignment: bool = False

    @property
    def auto_gradable_criteria(self) -> list[RubricCriterion]:
        """Criteria that can be auto-graded (not skipped)."""
        return [c for c in self.criteria if not c.skip_auto_grade]

    @property
    def auto_gradable_points(self) -> float:
        """Total points for auto-gradable criteria only."""
        return sum(c.max_points for c in self.auto_gradable_criteria)

    def get_criterion(self, criterion_id: str) -> Optional[RubricCriterion]:
        """Get a criterion by ID."""
        for c in self.criteria:
            if c.id == criterion_id:
                return c
        return None

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "assignment_type": self.assignment_type,
            "total_points": self.total_points,
            "is_team_assignment": self.is_team_assignment,
            "criteria": [
                {
                    "id": c.id,
                    "name": c.name,
                    "max_points": c.max_points,
                    "description": c.description,
                    "evidence_guidance": c.evidence_guidance,
                    "skip_auto_grade": c.skip_auto_grade,
                    "rating_levels": [
                        {
                            "name": rl.name,
                            "min_points": rl.min_points,
                            "max_points": rl.max_points,
                            "description": rl.description,
                        }
                        for rl in c.rating_levels
                    ],
                }
                for c in self.criteria
            ],
        }


def load_rubric_from_json(path: Path) -> Rubric:
    """Load a rubric from a JSON file."""
    with open(path) as f:
        data = json.load(f)

    criteria = []
    for c in data.get("criteria", []):
        rating_levels = [
            RatingLevel(
                name=rl["name"],
                min_points=rl["min_points"],
                max_points=rl["max_points"],
                description=rl["description"],
            )
            for rl in c.get("rating_levels", [])
        ]
        criteria.append(
            RubricCriterion(
                id=c["id"],
                name=c["name"],
                max_points=c["max_points"],
                description=c["description"],
                rating_levels=rating_levels,
                evidence_guidance=c.get("evidence_guidance", ""),
                skip_auto_grade=c.get("skip_auto_grade", False),
            )
        )

    return Rubric(
        id=data["id"],
        name=data["name"],
        total_points=data["total_points"],
        criteria=criteria,
        assignment_type=data.get("assignment_type", ""),
        is_team_assignment=data.get("is_team_assignment", False),
    )


def save_rubric_to_json(rubric: Rubric, path: Path) -> None:
    """Save a rubric to a JSON file."""
    with open(path, "w") as f:
        json.dump(rubric.to_dict(), f, indent=2)


def format_rubric_for_prompt(rubric: Rubric, criterion: RubricCriterion) -> str:
    """Format a rubric criterion for inclusion in a grading prompt."""
    lines = [
        f"## RUBRIC CRITERION: {criterion.name} ({criterion.max_points} points)",
        "",
        f"**Description:** {criterion.description}",
        "",
        "**Rating Levels:**",
    ]

    for level in criterion.rating_levels:
        if level.min_points == level.max_points:
            points_str = f"{level.max_points} pts"
        else:
            points_str = f"{level.max_points}-{level.min_points} pts"
        lines.append(f"- **{level.name}** ({points_str}): {level.description}")

    if criterion.evidence_guidance:
        lines.extend(["", f"**Evidence Guidance:** {criterion.evidence_guidance}"])

    return "\n".join(lines)


# Rubric registry for convenience
_RUBRICS: dict[str, Rubric] = {}


def register_rubric(rubric: Rubric) -> None:
    """Register a rubric for later retrieval."""
    _RUBRICS[rubric.id] = rubric


def get_rubric(rubric_id: str) -> Optional[Rubric]:
    """Get a registered rubric by ID."""
    return _RUBRICS.get(rubric_id)


def load_all_rubrics(rubrics_dir: Path) -> None:
    """Load and register all rubrics from a directory."""
    for json_file in rubrics_dir.glob("*.json"):
        rubric = load_rubric_from_json(json_file)
        register_rubric(rubric)
