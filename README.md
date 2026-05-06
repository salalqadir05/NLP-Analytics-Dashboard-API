# 📊 NLP Analytics Dashboard API

> A production-ready **Natural Language Processing API** that delivers deep text analytics: sentiment analysis, named entity recognition, keyword extraction, text summarization, toxicity detection, and batch analytics — all through a clean REST interface.

![Python](https://img.shields.io/badge/Python-3.11+-blue?logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green?logo=fastapi)
![spaCy](https://img.shields.io/badge/spaCy-3.7-09A3D5?logo=spacy)
![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-yellow?logo=huggingface)
![Docker](https://img.shields.io/badge/Docker-ready-blue?logo=docker)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

## 📌 Overview

This API solves a common enterprise problem: **extracting structured insight from unstructured text at scale.** Whether analyzing customer reviews, support tickets, social media posts, or documents — this pipeline delivers actionable NLP results in milliseconds.

### Use Cases
- 🛍️ E-commerce review analysis (sentiment trends, product mentions)
- 🎧 Customer support ticket prioritization (toxicity, urgency)
- 📰 News article analytics (entities, keywords, readability)
- 📣 Social media monitoring (sentiment distribution)
- 🏢 HR/Employee feedback analysis

---

## 🏗️ Architecture

```
Client Text Input
       │
       ▼
   FastAPI API Layer
       │
       ├── /analyze/text  ──► NLP Pipeline
       │                          │
       │               ┌──────────┼────────────┐
       │               │          │            │
       │           Sentiment     NER        Keywords
       │           (VADER +   (spaCy)     (TF-IDF)
       │           DistilBERT)
       │               │          │            │
       │           Toxicity   Summary    Readability
       │           (Rules)   (Extractive)  (Flesch)
       │               │
       │               └──► Unified NLPResult
       │
       └── /batch/analyze ──► Parallel NLP Pipeline
                                    │
                                    ▼
                             Aggregate Analytics
                             (Sentiment trends,
                              Top entities/keywords,
                              Toxicity summary)
```

---

## 🚀 Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/yourusername/nlp-analytics-dashboard.git
cd nlp-analytics-dashboard

python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt

# Download spaCy model
python -m spacy download en_core_web_sm
```

### 2. Run the API

```bash
uvicorn app.main:app --reload --port 8001
```

Visit: **http://localhost:8001/docs** for the interactive Swagger UI

---

## 🐳 Docker Deployment

```bash
docker-compose up --build
```

---

## 📡 API Reference

### 1. Analyze Single Text

**`POST /api/v1/analyze/text`**

```bash
curl -X POST "http://localhost:8001/api/v1/analyze/text" \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Apple Inc. reported record revenue of $94.8B. CEO Tim Cook credited iPhone 15 sales in Asia.",
    "include_summary": true,
    "include_entities": true,
    "top_keywords": 10
  }'
```

**Response:**
```json
{
  "word_count": 19,
  "sentence_count": 2,
  "char_count": 92,
  "avg_sentence_length": 9.5,
  "readability_score": 61.4,
  "readability_label": "Moderate",
  "language": "en",
  "sentiment": {
    "label": "POSITIVE",
    "score": 0.9812,
    "compound": 0.7184,
    "positive": 0.312,
    "negative": 0.0,
    "neutral": 0.688
  },
  "entities": [
    { "text": "Apple Inc.", "label": "ORG", "description": "Organization", "start": 0, "end": 10 },
    { "text": "$94.8B", "label": "MONEY", "description": "Monetary value", "start": 32, "end": 38 },
    { "text": "Tim Cook", "label": "PERSON", "description": "Person name", "start": 48, "end": 56 }
  ],
  "keywords": [
    { "text": "revenue", "score": 0.0812, "frequency": 1 },
    { "text": "apple", "score": 0.0741, "frequency": 1 }
  ],
  "summary": "Apple Inc. reported record revenue of $94.8B.",
  "toxicity_score": 0.0,
  "toxicity_label": "SAFE",
  "processing_time_ms": 18.4
}
```

---

### 2. Batch Analysis

**`POST /api/v1/batch/analyze`**

```bash
curl -X POST "http://localhost:8001/api/v1/batch/analyze" \
  -H "Content-Type: application/json" \
  -d '{
    "texts": [
      "I love this product! Best purchase ever.",
      "Terrible quality. Complete waste of money.",
      "It works fine, nothing special."
    ],
    "labels": ["review_1", "review_2", "review_3"]
  }'
```

**Response:**
```json
{
  "total_texts": 3,
  "total_words": 21,
  "sentiment_distribution": { "POSITIVE": 1, "NEGATIVE": 1, "NEUTRAL": 1 },
  "sentiment_percentages": { "POSITIVE": 33.3, "NEGATIVE": 33.3, "NEUTRAL": 33.3 },
  "avg_sentiment_score": 0.7241,
  "most_positive_text_index": 0,
  "most_negative_text_index": 1,
  "top_keywords": [
    { "text": "product", "count": 1 },
    { "text": "purchase", "count": 1 }
  ],
  "avg_toxicity_score": 0.02,
  "high_risk_count": 0,
  "avg_readability_score": 72.3,
  "readability_label": "Easy",
  "results": [...]
}
```

---

### 3. Quick Endpoints

```bash
# Sentiment only
POST /api/v1/analyze/sentiment?text=I love this

# Entities only
POST /api/v1/analyze/entities?text=Apple CEO Tim Cook announced...

# Keywords only
POST /api/v1/analyze/keywords?text=...&top_n=10
```

---

## 🔧 NLP Components

| Component | Technology | Notes |
|---|---|---|
| Sentiment Analysis | VADER + DistilBERT | Dual-model: rule-based + neural |
| Named Entity Recognition | spaCy `en_core_web_sm` | 18 entity types |
| Keyword Extraction | TF-IDF (custom) | No external API needed |
| Text Summarization | Extractive (sentence scoring) | Fast, offline |
| Toxicity Detection | Rule-based patterns | Extendable to classifiers |
| Readability | Flesch Reading Ease | Standard formula |

---

## 📦 Tech Stack

| Layer | Technology |
|---|---|
| API Framework | FastAPI + Uvicorn |
| NLP Core | spaCy, VADER, HuggingFace Transformers |
| ML Models | DistilBERT (SST-2 finetuned) |
| Data | NumPy, Pandas, scikit-learn |
| Containerization | Docker + Docker Compose |
| Testing | pytest + pytest-asyncio |

---

## 🗂️ Project Structure

```
nlp-analytics-dashboard/
├── app/
│   ├── main.py                    # FastAPI entry point
│   ├── nlp/
│   │   └── processor.py           # NLP pipeline (sentiment, NER, keywords...)
│   └── api/routes/
│       ├── analyze.py             # Single text endpoints
│       ├── batch.py               # Batch analytics endpoint
│       └── health.py              # Health check
├── tests/
│   └── test_nlp_api.py
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── README.md
```

---

## 🧪 Running Tests

```bash
pytest tests/ -v
```

---

## 📈 Performance

| Operation | Avg Latency |
|---|---|
| Single text analysis (VADER) | 5–15ms |
| Single text analysis (Transformer) | 50–200ms |
| Batch (50 texts, VADER) | 100–300ms |
| NER with spaCy | 10–40ms per text |

---

## 🤝 Contributing

Pull requests are welcome! Please open an issue first for major changes.

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

*Built by [Your Name](https://github.com/yourusername) — AI/ML Engineer specializing in NLP, LLM integration, and production-ready AI systems.*
