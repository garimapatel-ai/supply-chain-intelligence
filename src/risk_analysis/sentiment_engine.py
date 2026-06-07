"""
Sentiment Engine — BERT-based sentiment analysis on supplier news and market reports.
Generates risk scores from news sentiment for supply chain disruption prediction.
"""

import numpy as np
import re
import logging
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class SentimentResult:
    text: str
    sentiment: str        # positive, negative, neutral
    score: float          # [-1, 1]
    confidence: float
    risk_keywords: List[str]
    risk_score: float     # [0, 1] — higher = more supply chain risk
    entity: Optional[str]


RISK_KEYWORDS = {
    'critical': ['bankruptcy', 'shutdown', 'force majeure', 'collapse', 'crisis',
                 'catastrophic', 'emergency', 'evacuation'],
    'high': ['disruption', 'shortage', 'delay', 'strike', 'sanction', 'blockage',
             'flood', 'earthquake', 'war', 'embargo'],
    'medium': ['concern', 'risk', 'uncertain', 'volatile', 'pressure', 'constraint',
               'slowdown', 'congestion', 'backlog'],
    'low': ['monitor', 'watch', 'potential', 'possible', 'might', 'could'],
}

POSITIVE_WORDS = {'growth', 'increase', 'improve', 'strong', 'recovery', 'resilient',
                  'partnership', 'expansion', 'stable', 'reliable', 'surplus', 'efficiency'}
NEGATIVE_WORDS = {'decline', 'fall', 'loss', 'risk', 'disruption', 'shortage', 'delay',
                  'crisis', 'concern', 'volatile', 'uncertain', 'shortage', 'strike'}


class RuleBasedSentimentAnalyzer:
    """
    Lexicon-based sentiment analyzer for supply chain news.
    In production: replace with fine-tuned BERT (e.g. finbert, supply-chain-bert).
    """

    def analyze(self, text: str) -> Tuple[str, float, float]:
        """Returns (sentiment, score [-1,1], confidence)."""
        tokens = set(re.findall(r'\b\w+\b', text.lower()))
        pos_count = len(tokens & POSITIVE_WORDS)
        neg_count = len(tokens & NEGATIVE_WORDS)
        total = pos_count + neg_count

        if total == 0:
            return 'neutral', 0.0, 0.5

        score = (pos_count - neg_count) / total
        confidence = min(0.95, 0.5 + total * 0.05)

        if score > 0.1:
            sentiment = 'positive'
        elif score < -0.1:
            sentiment = 'negative'
        else:
            sentiment = 'neutral'

        return sentiment, round(score, 3), round(confidence, 3)


class SupplyChainRiskScorer:
    """Computes supply chain risk scores from text using keyword matching and sentiment."""

    def score(self, text: str) -> Tuple[float, List[str]]:
        """Returns (risk_score [0,1], matched_risk_keywords)."""
        text_lower = text.lower()
        matched = []
        risk_score = 0.0

        weights = {'critical': 1.0, 'high': 0.7, 'medium': 0.4, 'low': 0.2}
        for level, keywords in RISK_KEYWORDS.items():
            for kw in keywords:
                if kw in text_lower:
                    matched.append(kw)
                    risk_score += weights[level]

        # Normalize (cap at 1.0)
        risk_score = min(1.0, risk_score / 3.0)
        return round(risk_score, 3), matched


class NewsRiskSentimentEngine:
    """
    Full pipeline: news article → sentiment → risk score → entity extraction.
    Aggregates signals into per-supplier and per-region risk indices.
    """

    def __init__(self, model: str = 'rule_based'):
        self.sentiment_analyzer = RuleBasedSentimentAnalyzer()
        self.risk_scorer = SupplyChainRiskScorer()
        self.results: List[SentimentResult] = []
        logger.info(f"Sentiment engine initialized: {model}")

    def analyze(self, text: str, entity: Optional[str] = None) -> SentimentResult:
        """Analyze a single news article or supplier update."""
        sentiment, score, confidence = self.sentiment_analyzer.analyze(text)
        risk_score, risk_keywords = self.risk_scorer.score(text)

        # Negative sentiment amplifies risk score
        if sentiment == 'negative':
            risk_score = min(1.0, risk_score * 1.3)

        result = SentimentResult(
            text=text[:200],
            sentiment=sentiment,
            score=score,
            confidence=confidence,
            risk_keywords=risk_keywords[:5],
            risk_score=risk_score,
            entity=entity
        )
        self.results.append(result)
        return result

    def batch_analyze(self, articles: List[Dict]) -> pd.DataFrame:
        """Analyze a batch of news articles and return DataFrame."""
        import pandas as pd
        rows = []
        for art in articles:
            result = self.analyze(art.get('text', ''), art.get('entity'))
            rows.append({
                'entity': result.entity,
                'sentiment': result.sentiment,
                'score': result.score,
                'risk_score': result.risk_score,
                'confidence': result.confidence,
                'top_keywords': ', '.join(result.risk_keywords[:3]) if result.risk_keywords else '',
            })
        return pd.DataFrame(rows)

    def aggregate_risk_by_entity(self) -> Dict[str, Dict]:
        """Aggregate risk scores by supplier/region."""
        entity_scores: Dict[str, List[float]] = {}
        for r in self.results:
            if r.entity:
                entity_scores.setdefault(r.entity, []).append(r.risk_score)

        aggregated = {}
        for entity, scores in entity_scores.items():
            avg_risk = np.mean(scores)
            aggregated[entity] = {
                'avg_risk_score': round(avg_risk, 3),
                'risk_level': 'critical' if avg_risk > 0.7 else 'high' if avg_risk > 0.5
                              else 'medium' if avg_risk > 0.3 else 'low',
                'n_articles': len(scores),
                'trend': 'increasing' if len(scores) > 1 and scores[-1] > scores[0] else 'stable',
            }
        return aggregated


import pandas as pd

if __name__ == '__main__':
    engine = NewsRiskSentimentEngine()

    articles = [
        {'text': 'Major port congestion at Shanghai causing severe shipping delays and supply disruption.', 'entity': 'Shanghai Port'},
        {'text': 'Supplier XYZ reports strong Q3 results with expansion of manufacturing capacity.', 'entity': 'Supplier XYZ'},
        {'text': 'Earthquake in Taiwan disrupts semiconductor supply chain, shortage expected for months.', 'entity': 'Taiwan'},
        {'text': 'New trade sanctions create uncertainty for electronics component imports.', 'entity': 'Global'},
        {'text': 'Freight rates declining as shipping capacity improves and congestion eases.', 'entity': 'Shipping'},
    ]

    df = engine.batch_analyze(articles)
    print(f"\nSentiment Analysis Results:")
    print(df.to_string(index=False))

    risk_by_entity = engine.aggregate_risk_by_entity()
    print(f"\nRisk by Entity:")
    for entity, risk in risk_by_entity.items():
        print(f"  {entity}: {risk}")
