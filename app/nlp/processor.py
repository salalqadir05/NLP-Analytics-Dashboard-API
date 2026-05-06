"""
NLP Processor - Core text analysis engine.
Handles sentiment, NER, summarization, keywords, and toxicity detection.
"""

import re
import math
import logging
from typing import List, Dict, Any, Optional
from collections import Counter
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


# ─── Data Models ──────────────────────────────────────────────────────────────

@dataclass
class SentimentResult:
    label: str          # POSITIVE | NEGATIVE | NEUTRAL
    score: float        # confidence 0.0 – 1.0
    compound: float     # VADER compound score -1 to 1
    positive: float
    negative: float
    neutral: float


@dataclass
class Entity:
    text: str
    label: str          # PERSON, ORG, GPE, DATE, MONEY, ...
    start: int
    end: int
    description: str = ""


@dataclass
class Keyword:
    text: str
    score: float
    frequency: int


@dataclass
class NLPResult:
    text: str
    word_count: int
    sentence_count: int
    char_count: int
    avg_sentence_length: float
    sentiment: SentimentResult
    entities: List[Entity]
    keywords: List[Keyword]
    summary: str
    toxicity_score: float
    toxicity_label: str
    language: str
    readability_score: float   # Flesch Reading Ease
    processing_time_ms: float


# ─── Sentiment Analysis ────────────────────────────────────────────────────────

class SentimentAnalyzer:
    """
    Multi-model sentiment analysis:
    1. VADER (rule-based, fast, good for social media)
    2. Transformer (HuggingFace, accurate for formal text)
    Falls back gracefully if transformers not available.
    """

    def __init__(self):
        self._vader = None
        self._transformer = None
        self._load_models()

    def _load_models(self):
        try:
            from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
            self._vader = SentimentIntensityAnalyzer()
            logger.info("✅ VADER sentiment model loaded")
        except ImportError:
            logger.warning("⚠️  VADER not available. Install: pip install vaderSentiment")

        try:
            from transformers import pipeline
            self._transformer = pipeline(
                "sentiment-analysis",
                model="distilbert-base-uncased-finetuned-sst-2-english",
                truncation=True,
                max_length=512,
            )
            logger.info("✅ Transformer sentiment model loaded")
        except ImportError:
            logger.warning("⚠️  Transformers not available. Using VADER only.")

    def analyze(self, text: str) -> SentimentResult:
        """Run sentiment analysis. Prefers transformer, falls back to VADER."""
        if self._vader:
            scores = self._vader.polarity_scores(text)
            compound = scores["compound"]
            pos, neg, neu = scores["pos"], scores["neg"], scores["neu"]
        else:
            compound, pos, neg, neu = 0.0, 0.33, 0.33, 0.34  # neutral fallback

        # Determine label from compound
        if compound >= 0.05:
            label, score = "POSITIVE", (compound + 1) / 2
        elif compound <= -0.05:
            label, score = "NEGATIVE", (1 - compound) / 2
        else:
            label, score = "NEUTRAL", 1 - abs(compound)

        # Override with transformer if available (more accurate)
        if self._transformer:
            try:
                result = self._transformer(text[:512])[0]
                label = result["label"]
                score = round(result["score"], 4)
            except Exception as e:
                logger.warning(f"Transformer inference failed: {e}")

        return SentimentResult(
            label=label,
            score=round(score, 4),
            compound=round(compound, 4),
            positive=round(pos, 4),
            negative=round(neg, 4),
            neutral=round(neu, 4),
        )


# ─── Named Entity Recognition ─────────────────────────────────────────────────

ENTITY_DESCRIPTIONS = {
    "PERSON": "Person name",
    "ORG": "Organization",
    "GPE": "Country, city, or state",
    "LOC": "Non-GPE location",
    "DATE": "Date or time",
    "MONEY": "Monetary value",
    "PRODUCT": "Product name",
    "EVENT": "Named event",
    "WORK_OF_ART": "Creative work",
    "LAW": "Legal document",
    "LANGUAGE": "Language name",
    "PERCENT": "Percentage",
    "QUANTITY": "Quantity",
    "CARDINAL": "Numeric value",
}


class EntityExtractor:
    """Named Entity Recognition using spaCy."""

    def __init__(self):
        self._nlp = None
        self._load_model()

    def _load_model(self):
        try:
            import spacy
            self._nlp = spacy.load("en_core_web_sm")
            logger.info("✅ spaCy NER model loaded")
        except Exception as e:
            logger.warning(f"⚠️  spaCy not available: {e}. NER will return empty results.")

    def extract(self, text: str) -> List[Entity]:
        if not self._nlp:
            return self._regex_fallback(text)

        doc = self._nlp(text[:50_000])  # spaCy limit
        seen = set()
        entities = []
        for ent in doc.ents:
            key = (ent.text.strip(), ent.label_)
            if key in seen:
                continue
            seen.add(key)
            entities.append(Entity(
                text=ent.text.strip(),
                label=ent.label_,
                start=ent.start_char,
                end=ent.end_char,
                description=ENTITY_DESCRIPTIONS.get(ent.label_, ent.label_),
            ))
        return entities

    def _regex_fallback(self, text: str) -> List[Entity]:
        """Basic regex NER when spaCy is unavailable."""
        entities = []
        # URLs
        for m in re.finditer(r'https?://\S+', text):
            entities.append(Entity(m.group(), "URL", m.start(), m.end(), "Web URL"))
        # Email addresses
        for m in re.finditer(r'\b[\w.+-]+@[\w-]+\.\w+\b', text):
            entities.append(Entity(m.group(), "EMAIL", m.start(), m.end(), "Email address"))
        # Monetary values
        for m in re.finditer(r'\$[\d,]+(?:\.\d+)?(?:[MBK])?', text):
            entities.append(Entity(m.group(), "MONEY", m.start(), m.end(), "Monetary value"))
        return entities


# ─── Keyword Extraction ────────────────────────────────────────────────────────

STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "is", "are", "was", "were", "be", "been",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "shall", "can", "that", "this", "these",
    "those", "i", "you", "he", "she", "it", "we", "they", "my", "your",
    "his", "her", "its", "our", "their", "not", "no", "so", "if", "as",
    "about", "into", "through", "during", "before", "after", "above",
    "below", "between", "each", "more", "also", "than", "then", "just",
}


class KeywordExtractor:
    """TF-IDF based keyword extraction with optional YAKE support."""

    def extract(self, text: str, top_n: int = 15) -> List[Keyword]:
        """Extract keywords using TF-IDF scoring."""
        sentences = re.split(r'[.!?]+', text)
        words = re.findall(r'\b[a-z]{3,}\b', text.lower())
        filtered = [w for w in words if w not in STOPWORDS]

        if not filtered:
            return []

        # Term frequency
        tf = Counter(filtered)
        total = len(filtered)

        # Document frequency (per sentence)
        df = Counter()
        for sent in sentences:
            sent_words = set(re.findall(r'\b[a-z]{3,}\b', sent.lower()))
            for w in sent_words:
                if w not in STOPWORDS:
                    df[w] += 1

        n_docs = len(sentences) or 1

        # TF-IDF score
        scores = {}
        for word, count in tf.items():
            tf_score = count / total
            idf_score = math.log((n_docs + 1) / (df.get(word, 0) + 1)) + 1
            scores[word] = tf_score * idf_score

        top_words = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_n]
        return [
            Keyword(text=w, score=round(s, 4), frequency=tf[w])
            for w, s in top_words
        ]


# ─── Text Summarization ────────────────────────────────────────────────────────

class TextSummarizer:
    """
    Extractive summarization using sentence scoring.
    Falls back to a graceful truncation if needed.
    """

    def summarize(self, text: str, max_sentences: int = 3) -> str:
        sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', text) if len(s.strip()) > 20]
        if not sentences:
            return text[:300]
        if len(sentences) <= max_sentences:
            return " ".join(sentences)

        # Score sentences by keyword density and position
        words = re.findall(r'\b[a-z]{3,}\b', text.lower())
        word_freq = Counter(w for w in words if w not in STOPWORDS)

        scored = []
        for i, sent in enumerate(sentences):
            sent_words = re.findall(r'\b[a-z]{3,}\b', sent.lower())
            score = sum(word_freq.get(w, 0) for w in sent_words if w not in STOPWORDS)
            position_bonus = 1.5 if i < 3 else 1.0  # favor intro sentences
            scored.append((score * position_bonus, i, sent))

        top = sorted(scored, reverse=True)[:max_sentences]
        # Restore original order
        top_ordered = sorted(top, key=lambda x: x[1])
        return " ".join(s[2] for s in top_ordered)


# ─── Toxicity Detection ────────────────────────────────────────────────────────

TOXIC_PATTERNS = [
    r'\b(hate|kill|destroy|stupid|idiot|moron|loser|trash|garbage)\b',
    r'\b(racist|sexist|bigot)\b',
    r'\b(violence|attack|harm|threat)\b',
]


class ToxicityDetector:
    """Rule-based toxicity scoring. Replace with a classifier for production."""

    def score(self, text: str) -> tuple[float, str]:
        text_lower = text.lower()
        hits = sum(
            len(re.findall(pattern, text_lower))
            for pattern in TOXIC_PATTERNS
        )
        words = len(text.split()) or 1
        raw_score = min(hits / words * 10, 1.0)

        if raw_score < 0.1:
            label = "SAFE"
        elif raw_score < 0.4:
            label = "LOW_RISK"
        elif raw_score < 0.7:
            label = "MEDIUM_RISK"
        else:
            label = "HIGH_RISK"

        return round(raw_score, 4), label


# ─── Readability ──────────────────────────────────────────────────────────────

def flesch_reading_ease(text: str) -> float:
    """Compute Flesch Reading Ease score (0-100, higher = easier)."""
    sentences = max(len(re.split(r'[.!?]+', text)), 1)
    words = re.findall(r'\b\w+\b', text)
    if not words:
        return 0.0
    syllables = sum(_count_syllables(w) for w in words)
    score = 206.835 - 1.015 * (len(words) / sentences) - 84.6 * (syllables / len(words))
    return round(max(0.0, min(100.0, score)), 2)


def _count_syllables(word: str) -> int:
    word = word.lower().rstrip("e")
    vowels = re.findall(r'[aeiouy]+', word)
    return max(len(vowels), 1)


# ─── Master NLP Pipeline ──────────────────────────────────────────────────────

class NLPPipeline:
    """Orchestrates all NLP components into a single analysis pipeline."""

    def __init__(self):
        self.sentiment = SentimentAnalyzer()
        self.ner = EntityExtractor()
        self.keywords = KeywordExtractor()
        self.summarizer = TextSummarizer()
        self.toxicity = ToxicityDetector()

    def analyze(self, text: str) -> NLPResult:
        import time
        t0 = time.perf_counter()

        sentences = re.split(r'[.!?]+', text.strip())
        sentences = [s for s in sentences if s.strip()]
        words = text.split()

        sentiment = self.sentiment.analyze(text)
        entities = self.ner.extract(text)
        keywords = self.keywords.extract(text, top_n=15)
        summary = self.summarizer.summarize(text, max_sentences=3)
        tox_score, tox_label = self.toxicity.score(text)
        readability = flesch_reading_ease(text)

        elapsed_ms = (time.perf_counter() - t0) * 1000

        return NLPResult(
            text=text,
            word_count=len(words),
            sentence_count=len(sentences),
            char_count=len(text),
            avg_sentence_length=len(words) / max(len(sentences), 1),
            sentiment=sentiment,
            entities=entities,
            keywords=keywords,
            summary=summary,
            toxicity_score=tox_score,
            toxicity_label=tox_label,
            language="en",  # language detection can be added via langdetect
            readability_score=readability,
            processing_time_ms=round(elapsed_ms, 2),
        )


# Singleton
_pipeline: Optional[NLPPipeline] = None


def get_pipeline() -> NLPPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = NLPPipeline()
    return _pipeline
