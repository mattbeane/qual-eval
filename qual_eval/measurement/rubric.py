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


@dataclass
class Rubric:
    """A complete rubric with multiple criteria."""

    id: str
    name: str
    total_points: float
    criteria: list[RubricCriterion]
    is_team_assignment: bool = False

    @property
    def auto_gradable_criteria(self) -> list[RubricCriterion]:
        """Criteria that can be auto-graded (not skipped)."""
        return [c for c in self.criteria if not c.skip_auto_grade]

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
        is_team_assignment=data.get("is_team_assignment", False),
    )


def save_rubric_to_json(rubric: Rubric, path: Path) -> None:
    """Save a rubric to a JSON file."""
    with open(path, "w") as f:
        json.dump(rubric.to_dict(), f, indent=2)
