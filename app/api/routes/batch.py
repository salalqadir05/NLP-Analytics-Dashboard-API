"""
Batch Analysis Routes - Process multiple texts and return aggregate analytics.
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from typing import List, Dict, Any
from collections import Counter
import statistics

from app.nlp.processor import get_pipeline

router = APIRouter()


class BatchRequest(BaseModel):
    texts: List[str] = Field(..., min_length=1, max_length=100, description="List of texts to analyze")
    labels: List[str] = Field(default=[], description="Optional labels for each text (e.g., customer IDs)")

    class Config:
        json_schema_extra = {
            "example": {
                "texts": [
                    "I love this product! It works perfectly.",
                    "Terrible experience. The product broke after one day.",
                    "It's okay, nothing special but does the job.",
                ],
                "labels": ["review_1", "review_2", "review_3"],
            }
        }


class BatchResponse(BaseModel):
    total_texts: int
    total_words: int
    avg_words_per_text: float
    processing_time_ms: float

    # Sentiment distribution
    sentiment_distribution: Dict[str, int]
    sentiment_percentages: Dict[str, float]
    avg_sentiment_score: float
    most_positive_text_index: int
    most_negative_text_index: int

    # Entity summary
    top_entities: List[Dict[str, Any]]
    entity_type_distribution: Dict[str, int]

    # Keyword summary
    top_keywords: List[Dict[str, Any]]

    # Toxicity
    avg_toxicity_score: float
    high_risk_count: int
    toxicity_distribution: Dict[str, int]

    # Readability
    avg_readability_score: float
    readability_label: str

    # Per-item results
    results: List[Dict[str, Any]]


@router.post("/analyze", response_model=BatchResponse)
async def batch_analyze(request: BatchRequest):
    """
    Analyze a batch of texts and return:
    - Individual NLP results for each text
    - Aggregate analytics: sentiment trends, top entities, keyword frequency
    - Ideal for analyzing customer reviews, social posts, support tickets
    """
    if len(request.texts) > 100:
        raise HTTPException(status_code=400, detail="Maximum 100 texts per batch")

    pipeline = get_pipeline()
    import time
    t0 = time.perf_counter()

    results = []
    for i, text in enumerate(request.texts):
        if len(text.strip()) < 5:
            continue
        r = pipeline.analyze(text)
        label = request.labels[i] if i < len(request.labels) else f"text_{i}"
        results.append({
            "index": i,
            "label": label,
            "text_preview": text[:120] + "..." if len(text) > 120 else text,
            "word_count": r.word_count,
            "sentiment_label": r.sentiment.label,
            "sentiment_score": r.sentiment.score,
            "sentiment_compound": r.sentiment.compound,
            "entities": [e.__dict__ for e in r.entities[:5]],
            "keywords": [k.text for k in r.keywords[:5]],
            "toxicity_score": r.toxicity_score,
            "toxicity_label": r.toxicity_label,
            "readability_score": r.readability_score,
            "summary": r.summary,
        })

    elapsed_ms = (time.perf_counter() - t0) * 1000

    if not results:
        raise HTTPException(status_code=422, detail="No valid texts to process")

    # ─── Aggregate Analytics ────────────────────────────────────
    sentiment_dist = Counter(r["sentiment_label"] for r in results)
    total = len(results)
    sentiment_pct = {k: round(v / total * 100, 1) for k, v in sentiment_dist.items()}

    compounds = [r["sentiment_compound"] for r in results]
    most_pos_idx = max(range(len(results)), key=lambda i: results[i]["sentiment_compound"])
    most_neg_idx = min(range(len(results)), key=lambda i: results[i]["sentiment_compound"])

    # Entity aggregation
    all_entities = []
    entity_type_dist: Counter = Counter()
    for r in results:
        for e in r["entities"]:
            all_entities.append(e["text"])
            entity_type_dist[e["label"]] += 1

    entity_freq = Counter(all_entities)
    top_entities = [
        {"text": text, "count": count}
        for text, count in entity_freq.most_common(10)
    ]

    # Keyword aggregation
    all_keywords = []
    for r in results:
        all_keywords.extend(r["keywords"])
    keyword_freq = Counter(all_keywords)
    top_keywords = [
        {"text": kw, "count": cnt}
        for kw, cnt in keyword_freq.most_common(15)
    ]

    # Toxicity
    tox_dist = Counter(r["toxicity_label"] for r in results)
    high_risk = sum(1 for r in results if r["toxicity_label"] == "HIGH_RISK")
    avg_tox = statistics.mean(r["toxicity_score"] for r in results)

    # Readability
    avg_read = statistics.mean(r["readability_score"] for r in results)
    if avg_read >= 70:
        read_label = "Easy"
    elif avg_read >= 50:
        read_label = "Moderate"
    else:
        read_label = "Difficult"

    total_words = sum(r["word_count"] for r in results)

    return BatchResponse(
        total_texts=total,
        total_words=total_words,
        avg_words_per_text=round(total_words / total, 1),
        processing_time_ms=round(elapsed_ms, 2),
        sentiment_distribution=dict(sentiment_dist),
        sentiment_percentages=sentiment_pct,
        avg_sentiment_score=round(statistics.mean(r["sentiment_score"] for r in results), 4),
        most_positive_text_index=most_pos_idx,
        most_negative_text_index=most_neg_idx,
        top_entities=top_entities,
        entity_type_distribution=dict(entity_type_dist),
        top_keywords=top_keywords,
        avg_toxicity_score=round(avg_tox, 4),
        high_risk_count=high_risk,
        toxicity_distribution=dict(tox_dist),
        avg_readability_score=round(avg_read, 2),
        readability_label=read_label,
        results=results,
    )
