"""
NLP Analytics Dashboard - FastAPI Backend
Provides NLP analysis endpoints: sentiment, entities, summarization, keywords, toxicity.
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import uvicorn
import logging

from app.api.routes import analyze, batch, health
from app.core.config import settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="NLP Analytics Dashboard API",
    description="""
    A comprehensive NLP analytics API providing:
    - 📊 Sentiment Analysis (VADER + Transformer models)
    - 🏷️ Named Entity Recognition (spaCy)
    - 📝 Text Summarization (Extractive + Abstractive)
    - 🔑 Keyword Extraction (TF-IDF + YAKE)
    - 🚨 Toxicity Detection
    - 📈 Batch Processing with analytics reports
    """,
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router, prefix="/api/v1", tags=["Health"])
app.include_router(analyze.router, prefix="/api/v1/analyze", tags=["Analyze"])
app.include_router(batch.router, prefix="/api/v1/batch", tags=["Batch"])

if __name__ == "__main__":
    uvicorn.run("app.main:app", host="0.0.0.0", port=8001, reload=True)
