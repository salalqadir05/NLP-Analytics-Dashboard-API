"""
Tests for NLP Analytics Dashboard API
"""

import pytest
from httpx import AsyncClient, ASGITransport

from app.main import app


SAMPLE_TEXT = """
Apple Inc. reported record-breaking quarterly revenue of $94.8 billion, 
exceeding analyst expectations by 8%. CEO Tim Cook credited the results 
to exceptional iPhone 15 performance in emerging markets, particularly India 
and Southeast Asia. The services division also showed remarkable growth, 
reaching $24.2 billion — a 16% increase year-over-year. Investors reacted 
positively, driving AAPL shares up 4.2% in after-hours trading.
"""

NEGATIVE_TEXT = "This product is absolutely terrible. I hate it. Complete waste of money."


@pytest.mark.asyncio
async def test_health():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        r = await client.get("/api/v1/health")
    assert r.status_code == 200
    assert r.json()["status"] == "healthy"


@pytest.mark.asyncio
async def test_analyze_text_full():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        r = await client.post("/api/v1/analyze/text", json={"text": SAMPLE_TEXT})
    assert r.status_code == 200
    data = r.json()
    assert data["word_count"] > 0
    assert data["sentiment"]["label"] in ["POSITIVE", "NEGATIVE", "NEUTRAL"]
    assert isinstance(data["keywords"], list)
    assert isinstance(data["entities"], list)
    assert "summary" in data
    assert data["processing_time_ms"] > 0


@pytest.mark.asyncio
async def test_sentiment_positive():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        r = await client.post("/api/v1/analyze/text", json={"text": SAMPLE_TEXT})
    data = r.json()
    # Financial good news should score positive
    assert data["sentiment"]["label"] == "POSITIVE"


@pytest.mark.asyncio
async def test_sentiment_negative():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        r = await client.post("/api/v1/analyze/text", json={"text": NEGATIVE_TEXT})
    data = r.json()
    assert r.status_code == 200
    assert data["sentiment"]["label"] == "NEGATIVE"


@pytest.mark.asyncio
async def test_readability_fields():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        r = await client.post("/api/v1/analyze/text", json={"text": SAMPLE_TEXT})
    data = r.json()
    assert 0.0 <= data["readability_score"] <= 100.0
    assert data["readability_label"] in ["Easy", "Moderate", "Difficult", "Very Difficult"]


@pytest.mark.asyncio
async def test_batch_analyze():
    texts = [
        "I love this product! Best purchase ever.",
        "Absolutely terrible. Total disaster.",
        "It's fine, works as expected.",
    ]
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        r = await client.post(
            "/api/v1/batch/analyze",
            json={"texts": texts, "labels": ["review_1", "review_2", "review_3"]},
        )
    assert r.status_code == 200
    data = r.json()
    assert data["total_texts"] == 3
    assert set(data["sentiment_distribution"].keys()).issubset({"POSITIVE", "NEGATIVE", "NEUTRAL"})
    assert len(data["results"]) == 3


@pytest.mark.asyncio
async def test_batch_too_large():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        r = await client.post(
            "/api/v1/batch/analyze",
            json={"texts": ["test text"] * 101},
        )
    assert r.status_code == 400


@pytest.mark.asyncio
async def test_text_too_short():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        r = await client.post("/api/v1/analyze/text", json={"text": "hi"})
    assert r.status_code == 422
