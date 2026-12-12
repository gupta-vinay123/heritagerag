from typing import Dict, Literal, Optional
from pydantic import BaseModel, Field

AspectSentiment = Literal["positive", "negative", "neutral", "not_mentioned"]

class AspectLabels(BaseModel):
    crowd: AspectSentiment = "not_mentioned"
    cleanliness_maintenance: AspectSentiment = "not_mentioned"
    tickets_queue: AspectSentiment = "not_mentioned"
    guides_scams: AspectSentiment = "not_mentioned"
    accessibility: AspectSentiment = "not_mentioned"
    photography: AspectSentiment = "not_mentioned"
    value_for_money: AspectSentiment = "not_mentioned"

class ReviewRecord(BaseModel):
    review_id: str                        # e.g., "amber_fort_000142"
    site_id: str                          # e.g., "amber_fort"
    site_name: str                        # e.g., "Amber Fort"
    source: Literal["serpapi_gmaps", "kaggle", "tripadvisor_playwright"]
    text_original: str
    text_clean: str = ""
    language: str = "unknown"             # "en", "hi", "hi-en" (Hinglish), "other"
    rating: Optional[float] = None        # 1.0 to 5.0
    date: Optional[str] = None            # ISO "YYYY-MM-DD"
    season: Literal["winter", "summer", "monsoon", "unknown"] = "unknown"
    reviewer_hash: str                    # SHA-256 of reviewer name/ID
    spam_score: float = 0.0               # 0.0 (clean) to 1.0 (spam)
    relevance_score: float = 1.0          # 0.0 (off-topic) to 1.0 (on-topic)
    aspects: AspectLabels = Field(default_factory=AspectLabels)