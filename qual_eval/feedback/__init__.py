"""Feedback module - Generate useful output."""

from .quantitative import generate_score_report
from .qualitative import generate_feedback, Feedback

__all__ = ["generate_score_report", "generate_feedback", "Feedback"]
