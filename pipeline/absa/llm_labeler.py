"""LLM-based ABSA labeler for generating silver annotations."""

from __future__ import annotations

from pipeline.schemas import ABSALabel, FilteredReviewRecord


def label_review_with_llm(review: FilteredReviewRecord) -> ABSALabel:
    """Prompt an LLM (Ollama or OpenAI) to extract aspect-sentiment pairs."""
    return ABSALabel(review_id=review.review_id, aspects=[], labeler="llm")
