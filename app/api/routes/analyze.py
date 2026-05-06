"""
Text Analysis Routes - Single text NLP analysis endpoint
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from typing import List, Optional

from app.nlp.processor import get_pipeline, NLPResult

router = APIRouter()


class AnalyzeRequest(BaseModel):
    text: str = Field(..., min_length=10, max_length=50_000, description="Text to analyze")
    include_summary: bool = Field(default=True)
    include_entities: bool = Field(default=True)
    include_keywords: bool = Field(default=True)
    include_toxicity: bool = Field(default=True)
    top_keywords: int = Field(default=15, ge=1, le=50)

    class Config:
        json_schema_extra = {
            "example": {
                "text": "Apple Inc. announced record quarterly earnings of $94.8 billion, "
                        "driven by strong iPhone 15 sales in Asia. CEO Tim Cook credited the "
                        "results to continued innovation in services and wearables.",
                "include_summary": True,
                "include_entities": True,
                "include_keywords": True,
                "top_keywords": 10,
            }
        }


class SentimentOut(BaseModel):
    label: str
    score: float
    compound: float
    positive: float
    negative: float
    neutral: float


class EntityOut(BaseModel):
    text: str
    label: str
    start: int
    end: int
    description: str


class KeywordOut(BaseModel):
    text: str
    score: float
    frequency: int


class AnalyzeResponse(BaseModel):
    word_count: int
    sentence_count: int
    char_count: int
    avg_sentence_length: float
    readability_score: float
    readability_label: str
    language: str
    sentiment: SentimentOut
    entities: List[EntityOut]
    keywords: List[KeywordOut]
    summary: str
    toxicity_score: float
    toxicity_label: str
    processing_time_ms: float


def _readability_label(score: float) -> str:
    if score >= 70:
        return "Easy"
    elif score >= 50:
        return "Moderate"
    elif score >= 30:
        return "Difficult"
    else:
        return "Very Difficult"


@router.post("/text", response_model=AnalyzeResponse)
async def analyze_text(request: AnalyzeRequest):
    """
    Perform comprehensive NLP analysis on a text input.
    
    Returns sentiment analysis, named entities, keywords, extractive summary,
    toxicity score, and readability metrics.
    """
    pipeline = get_pipeline()

    try:
        result = pipeline.analyze(request.text)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"NLP processing failed: {str(e)}")

    entities = result.entities if request.include_entities else []
    keywords = result.keywords[:request.top_keywords] if request.include_keywords else []
    summary = result.summary if request.include_summary else ""

    return AnalyzeResponse(
        word_count=result.word_count,
        sentence_count=result.sentence_count,
        char_count=result.char_count,
        avg_sentence_length=round(result.avg_sentence_length, 2),
        readability_score=result.readability_score,
        readability_label=_readability_label(result.readability_score),
        language=result.language,
        sentiment=SentimentOut(**result.sentiment.__dict__),
        entities=[EntityOut(**e.__dict__) for e in entities],
        keywords=[KeywordOut(**k.__dict__) for k in keywords],
        summary=summary,
        toxicity_score=result.toxicity_score,
        toxicity_label=result.toxicity_label,
        processing_time_ms=result.processing_time_ms,
    )


@router.post("/sentiment")
async def analyze_sentiment_only(text: str):
    """Quick sentiment-only endpoint for lightweight integrations."""
    pipeline = get_pipeline()
    result = pipeline.sentiment.analyze(text)
    return {
        "label": result.label,
        "score": result.score,
        "compound": result.compound,
    }


@router.post("/entities")
async def extract_entities_only(text: str):
    """Extract named entities from text."""
    pipeline = get_pipeline()
    entities = pipeline.ner.extract(text)
    return {
        "entities": [e.__dict__ for e in entities],
        "count": len(entities),
    }


@router.post("/keywords")
async def extract_keywords_only(text: str, top_n: int = 10):
    """Extract top keywords from text."""
    pipeline = get_pipeline()
    keywords = pipeline.keywords.extract(text, top_n=top_n)
    return {
        "keywords": [k.__dict__ for k in keywords],
    }
