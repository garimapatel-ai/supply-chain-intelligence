"""
Supply Chain News & Risk Analyzer
==================================
GPT-4o + RAG pipeline for real-time supplier risk intelligence
from news articles, SEC filings, and geopolitical reports.

Components:
- Multi-source news ingestion (RSS, APIs, web scraping)
- Semantic embedding + vector store for RAG retrieval
- GPT-4o risk assessment with structured output
- BERT sentiment analysis for market signals
- Knowledge graph construction for supply chain relationships
- Automated alert generation with severity scoring

Author: Garima Patel
"""

import os
import json
import hashlib
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from enum import Enum
import numpy as np

logger = logging.getLogger(__name__)


# ============================================================
# STEP 1: NEWS DATA MODELS & CONFIGURATION
# ============================================================

class RiskCategory(Enum):
    GEOPOLITICAL = "geopolitical"
    FINANCIAL = "financial"
    OPERATIONAL = "operational"
    REGULATORY = "regulatory"
    NATURAL_DISASTER = "natural_disaster"
    CYBER_SECURITY = "cyber_security"
    LABOR = "labor"
    ENVIRONMENTAL = "environmental"
    REPUTATIONAL = "reputational"
    TRADE_POLICY = "trade_policy"


class SeverityLevel(Enum):
    CRITICAL = 5
    HIGH = 4
    MEDIUM = 3
    LOW = 2
    INFO = 1


@dataclass
class NewsArticle:
    """Represents an ingested news article."""
    article_id: str
    title: str
    content: str
    source: str
    published_date: datetime
    url: str
    language: str = "en"
    authors: List[str] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)
    embedding: Optional[np.ndarray] = None
    sentiment_score: float = 0.0
    relevance_score: float = 0.0


@dataclass
class RiskAlert:
    """Generated risk alert from analysis."""
    alert_id: str
    supplier_id: str
    supplier_name: str
    risk_category: RiskCategory
    severity: SeverityLevel
    title: str
    summary: str
    evidence: List[str]
    affected_products: List[str]
    recommended_actions: List[str]
    confidence_score: float
    source_articles: List[str]
    created_at: datetime = field(default_factory=datetime.now)
    expires_at: Optional[datetime] = None


@dataclass
class SupplierRiskProfile:
    """Comprehensive risk profile for a supplier."""
    supplier_id: str
    supplier_name: str
    country: str
    overall_risk_score: float
    risk_breakdown: Dict[str, float]
    active_alerts: List[RiskAlert]
    sentiment_trend: List[float]
    news_volume_trend: List[int]
    last_updated: datetime = field(default_factory=datetime.now)


# ============================================================
# STEP 2: NEWS INGESTION ENGINE
# ============================================================

class NewsIngestionEngine:
    """
    Multi-source news ingestion with deduplication and cleaning.
    Sources: RSS feeds, NewsAPI, web scraping, SEC EDGAR.
    """

    def __init__(self, config: Optional[Dict] = None):
        self.config = config or self._default_config()
        self.seen_hashes = set()
        self.source_stats = {}

    def _default_config(self) -> Dict:
        return {
            "rss_feeds": [
                "https://feeds.reuters.com/reuters/businessNews",
                "https://feeds.bloomberg.com/markets/news",
                "https://rss.nytimes.com/services/xml/rss/nyt/Business.xml",
                "https://feeds.feedburner.com/supply-chain-brain",
                "https://www.scmr.com/rss",
            ],
            "news_api_key": os.getenv("NEWS_API_KEY", ""),
            "sec_edgar_email": os.getenv("SEC_EDGAR_EMAIL", ""),
            "supply_chain_keywords": [
                "supply chain disruption", "factory shutdown", "port congestion",
                "semiconductor shortage", "raw material price", "trade tariff",
                "sanctions", "logistics delay", "supplier bankruptcy",
                "labor strike", "natural disaster factory", "cyber attack",
                "export ban", "shipping container", "freight rates",
                "inventory shortage", "production halt", "recall",
            ],
            "max_articles_per_source": 100,
            "dedup_window_hours": 72,
            "min_content_length": 200,
        }

    def ingest_from_rss(self, feed_url: str) -> List[NewsArticle]:
        """Parse RSS feed and extract articles."""
        try:
            import feedparser
            feed = feedparser.parse(feed_url)
            articles = []

            for entry in feed.entries[:self.config["max_articles_per_source"]]:
                content = entry.get("summary", "") or entry.get("description", "")
                if len(content) < self.config["min_content_length"]:
                    continue

                article_hash = self._compute_hash(entry.get("title", "") + content)
                if article_hash in self.seen_hashes:
                    continue

                self.seen_hashes.add(article_hash)

                published = datetime(*entry.published_parsed[:6]) \
                    if hasattr(entry, "published_parsed") and entry.published_parsed \
                    else datetime.now()

                article = NewsArticle(
                    article_id=article_hash[:16],
                    title=entry.get("title", "Untitled"),
                    content=self._clean_html(content),
                    source=feed.feed.get("title", feed_url),
                    published_date=published,
                    url=entry.get("link", ""),
                    authors=[a.get("name", "") for a in entry.get("authors", [])],
                    tags=[t.get("term", "") for t in entry.get("tags", [])],
                )
                articles.append(article)

            self.source_stats[feed_url] = len(articles)
            logger.info(f"Ingested {len(articles)} articles from {feed_url}")
            return articles

        except Exception as e:
            logger.error(f"RSS ingestion failed for {feed_url}: {e}")
            return []

    def ingest_from_newsapi(
        self,
        query: str,
        from_date: Optional[datetime] = None,
        language: str = "en",
    ) -> List[NewsArticle]:
        """Fetch articles from NewsAPI with supply chain filters."""
        try:
            import requests

            if not self.config["news_api_key"]:
                logger.warning("NewsAPI key not configured")
                return []

            from_date = from_date or (datetime.now() - timedelta(days=7))

            params = {
                "q": query,
                "from": from_date.strftime("%Y-%m-%d"),
                "language": language,
                "sortBy": "relevancy",
                "pageSize": min(100, self.config["max_articles_per_source"]),
                "apiKey": self.config["news_api_key"],
            }

            response = requests.get(
                "https://newsapi.org/v2/everything",
                params=params,
                timeout=30,
            )
            data = response.json()

            articles = []
            for item in data.get("articles", []):
                content = (item.get("content") or "") + " " + (item.get("description") or "")
                if len(content.strip()) < self.config["min_content_length"]:
                    continue

                article_hash = self._compute_hash(item.get("title", "") + content)
                if article_hash in self.seen_hashes:
                    continue
                self.seen_hashes.add(article_hash)

                articles.append(NewsArticle(
                    article_id=article_hash[:16],
                    title=item.get("title", "Untitled"),
                    content=content.strip(),
                    source=item.get("source", {}).get("name", "Unknown"),
                    published_date=datetime.fromisoformat(
                        item["publishedAt"].replace("Z", "+00:00")
                    ) if item.get("publishedAt") else datetime.now(),
                    url=item.get("url", ""),
                    authors=[item["author"]] if item.get("author") else [],
                ))

            logger.info(f"Ingested {len(articles)} from NewsAPI for '{query}'")
            return articles

        except Exception as e:
            logger.error(f"NewsAPI ingestion failed: {e}")
            return []

    def ingest_sec_filings(
        self,
        company_cik: str,
        filing_types: List[str] = None,
    ) -> List[NewsArticle]:
        """Ingest SEC EDGAR filings (10-K, 10-Q, 8-K) for supplier analysis."""
        try:
            import requests

            filing_types = filing_types or ["10-K", "10-Q", "8-K"]
            headers = {"User-Agent": self.config.get("sec_edgar_email", "bot@example.com")}

            url = (
                f"https://efts.sec.gov/LATEST/search-index?"
                f"q=%22supply+chain%22+OR+%22risk+factor%22"
                f"&dateRange=custom&startdt="
                f"{(datetime.now() - timedelta(days=365)).strftime('%Y-%m-%d')}"
                f"&enddt={datetime.now().strftime('%Y-%m-%d')}"
                f"&forms={','.join(filing_types)}"
            )

            response = requests.get(url, headers=headers, timeout=30)
            filings = response.json().get("hits", {}).get("hits", [])

            articles = []
            for filing in filings[:20]:
                source_data = filing.get("_source", {})
                content = source_data.get("file_description", "")

                articles.append(NewsArticle(
                    article_id=f"sec_{source_data.get('file_num', 'unknown')}",
                    title=f"SEC {source_data.get('form_type', 'Filing')} - "
                          f"{source_data.get('display_names', ['Unknown'])[0]}",
                    content=content,
                    source="SEC EDGAR",
                    published_date=datetime.strptime(
                        source_data.get("file_date", "2024-01-01"), "%Y-%m-%d"
                    ),
                    url=f"https://www.sec.gov/cgi-bin/browse-edgar?"
                        f"action=getcompany&CIK={company_cik}",
                    tags=["sec_filing", source_data.get("form_type", "")],
                ))

            return articles

        except Exception as e:
            logger.error(f"SEC EDGAR ingestion failed: {e}")
            return []

    def generate_synthetic_news(self, n_articles: int = 5000) -> List[NewsArticle]:
        """Generate realistic synthetic news corpus for development/testing."""
        np.random.seed(42)

        headlines_templates = [
            "{company} faces supply chain disruption due to {event} in {region}",
            "Trade tensions between {country1} and {country2} threaten {industry} supply chains",
            "{company} reports {pct}% decline in Q{quarter} shipments amid {event}",
            "Port congestion at {port} delays {product} deliveries by {days} days",
            "{region} hit by {disaster}, disrupting {industry} manufacturing",
            "New {country} tariffs on {product} to impact global supply chains",
            "{company} diversifies suppliers after {event} exposes vulnerabilities",
            "Semiconductor shortage forces {company} to cut {product} production by {pct}%",
            "{company} supplier {supplier} files for bankruptcy protection",
            "Labor strikes at {company} {region} factory enter week {week}",
            "Cyber attack on {company} disrupts logistics operations for {days} days",
            "{country} imposes export restrictions on {material} affecting {industry}",
            "Freight rates surge {pct}% on {route} amid {event}",
            "{company} recalls {n_units} units of {product} due to {defect}",
            "ESG concerns raised over {company} supplier practices in {region}",
        ]

        companies = [
            "Apple", "Samsung", "TSMC", "Intel", "Toyota", "Tesla",
            "Foxconn", "Amazon", "Nike", "Boeing", "BASF", "Siemens",
            "3M", "Caterpillar", "Pfizer", "Johnson & Johnson",
        ]
        regions = [
            "Southeast Asia", "Eastern Europe", "Latin America", "Sub-Saharan Africa",
            "East China", "Southern India", "Northern Mexico", "Western Europe",
            "Taiwan Strait", "Middle East", "Baltic States", "Korean Peninsula",
        ]
        events = [
            "typhoon season", "political instability", "COVID-19 resurgence",
            "flooding", "earthquake", "military conflict", "trade embargo",
            "worker shortage", "energy crisis", "regulatory changes",
            "infrastructure failure", "sanctions escalation",
        ]
        industries = [
            "semiconductor", "automotive", "pharmaceutical", "electronics",
            "aerospace", "consumer goods", "energy", "agriculture",
        ]
        products = [
            "chips", "batteries", "raw materials", "displays",
            "engines", "medical devices", "solar panels", "rare earth minerals",
        ]
        countries = ["US", "China", "EU", "Japan", "South Korea", "India", "Germany", "UK"]
        sources = [
            "Reuters", "Bloomberg", "Financial Times", "Wall Street Journal",
            "Supply Chain Dive", "CNBC", "Nikkei Asia", "The Guardian",
        ]

        articles = []
        base_date = datetime.now()

        for i in range(n_articles):
            template = np.random.choice(headlines_templates)
            fill_values = {
                "company": np.random.choice(companies),
                "region": np.random.choice(regions),
                "event": np.random.choice(events),
                "industry": np.random.choice(industries),
                "product": np.random.choice(products),
                "country": np.random.choice(countries),
                "country1": np.random.choice(countries),
                "country2": np.random.choice(countries),
                "supplier": f"Supplier-{np.random.randint(1, 200)}",
                "port": np.random.choice(["Shanghai", "Rotterdam", "Los Angeles", "Singapore"]),
                "route": np.random.choice(["Asia-US", "Asia-Europe", "Intra-Asia"]),
                "disaster": np.random.choice(["earthquake", "typhoon", "flooding", "wildfire"]),
                "material": np.random.choice(["lithium", "cobalt", "silicon", "rare earths"]),
                "defect": np.random.choice(["quality issues", "safety concern", "compliance failure"]),
                "pct": str(np.random.randint(5, 60)),
                "days": str(np.random.randint(3, 45)),
                "week": str(np.random.randint(1, 12)),
                "quarter": str(np.random.randint(1, 4)),
                "n_units": f"{np.random.randint(10, 500)}K",
            }

            title = template
            for key, val in fill_values.items():
                title = title.replace("{" + key + "}", val)

            # Generate realistic article body
            body_paragraphs = [
                f"In a development that could reshape global supply chains, {title.lower()}.",
                f"Industry analysts at {np.random.choice(['McKinsey', 'Gartner', 'Deloitte'])} "
                f"estimate the disruption could cost the {np.random.choice(industries)} industry "
                f"between ${np.random.randint(1, 50)} billion and ${np.random.randint(50, 200)} "
                f"billion over the next {np.random.randint(6, 24)} months.",
                f"\"This represents a significant risk to our supply chain resilience,\" said "
                f"{np.random.choice(['the CEO', 'a spokesperson', 'the VP of Operations'])} of "
                f"{np.random.choice(companies)}. Companies are scrambling to find alternative "
                f"suppliers and diversify their sourcing strategies.",
                f"The situation is being closely monitored by procurement teams worldwide, as "
                f"{np.random.choice(regions)} accounts for approximately "
                f"{np.random.randint(15, 65)}% of global {np.random.choice(products)} production.",
                f"Market reaction has been swift, with {np.random.choice(products)} futures "
                f"{'rising' if np.random.random() > 0.3 else 'falling'} "
                f"{np.random.uniform(1.5, 12.0):.1f}% in early trading.",
            ]

            content = "\n\n".join(body_paragraphs)
            pub_date = base_date - timedelta(
                days=np.random.randint(0, 365),
                hours=np.random.randint(0, 24),
            )

            article_hash = hashlib.md5(f"{title}_{i}".encode()).hexdigest()

            article = NewsArticle(
                article_id=article_hash[:16],
                title=title,
                content=content,
                source=np.random.choice(sources),
                published_date=pub_date,
                url=f"https://example.com/news/{article_hash[:12]}",
                tags=[np.random.choice(list(RiskCategory)).value for _ in range(3)],
                sentiment_score=np.random.uniform(-1.0, 0.3),  # mostly negative news
            )
            articles.append(article)

        logger.info(f"Generated {len(articles)} synthetic news articles")
        return articles

    def _clean_html(self, text: str) -> str:
        """Remove HTML tags and clean whitespace."""
        import re
        clean = re.sub(r"<[^>]+>", " ", text)
        clean = re.sub(r"\s+", " ", clean).strip()
        return clean

    def _compute_hash(self, text: str) -> str:
        """Compute content hash for deduplication."""
        return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ============================================================
# STEP 3: SEMANTIC EMBEDDING & VECTOR STORE (RAG)
# ============================================================

class SupplyChainRAG:
    """
    RAG pipeline for supply chain risk intelligence.
    Embeds articles → vector store → hybrid retrieval → GPT-4o analysis.
    """

    def __init__(self, embedding_model: str = "all-MiniLM-L6-v2"):
        self.embedding_model_name = embedding_model
        self.encoder = None
        self.vector_store = None
        self.bm25_index = None
        self.articles_db: Dict[str, NewsArticle] = {}
        self.embeddings_matrix: Optional[np.ndarray] = None

    def initialize(self):
        """Load embedding model and initialize stores."""
        try:
            from sentence_transformers import SentenceTransformer
            self.encoder = SentenceTransformer(self.embedding_model_name)
            logger.info(f"Loaded embedding model: {self.embedding_model_name}")
        except ImportError:
            logger.warning("sentence-transformers not installed, using TF-IDF fallback")
            self.encoder = None

        self._init_vector_store()
        logger.info("RAG pipeline initialized")

    def _init_vector_store(self):
        """Initialize Pinecone or ChromaDB vector store."""
        try:
            import chromadb
            self.vector_store = chromadb.Client()
            self.collection = self.vector_store.get_or_create_collection(
                name="supply_chain_news",
                metadata={"hnsw:space": "cosine"},
            )
            self.store_type = "chromadb"
            logger.info("Initialized ChromaDB vector store")
        except ImportError:
            self.store_type = "numpy"
            self.embeddings_list = []
            self.ids_list = []
            logger.info("Using NumPy-based vector store fallback")

    def embed_articles(self, articles: List[NewsArticle], batch_size: int = 64):
        """Embed articles and store in vector database."""
        texts = [f"{a.title}. {a.content[:1000]}" for a in articles]

        if self.encoder:
            embeddings = self.encoder.encode(
                texts,
                batch_size=batch_size,
                show_progress_bar=True,
                normalize_embeddings=True,
            )
        else:
            embeddings = self._tfidf_fallback(texts)

        for article, embedding in zip(articles, embeddings):
            article.embedding = embedding
            self.articles_db[article.article_id] = article

        if self.store_type == "chromadb":
            for i in range(0, len(articles), batch_size):
                batch_arts = articles[i:i + batch_size]
                batch_embs = embeddings[i:i + batch_size]
                self.collection.upsert(
                    ids=[a.article_id for a in batch_arts],
                    embeddings=[e.tolist() for e in batch_embs],
                    metadatas=[{
                        "source": a.source,
                        "date": a.published_date.isoformat(),
                        "sentiment": float(a.sentiment_score),
                    } for a in batch_arts],
                    documents=[a.title for a in batch_arts],
                )
        else:
            self.embeddings_list.extend(embeddings)
            self.ids_list.extend([a.article_id for a in articles])
            self.embeddings_matrix = np.vstack(self.embeddings_list) \
                if self.embeddings_list else np.array([])

        self._build_bm25_index(articles)
        logger.info(f"Embedded and indexed {len(articles)} articles")

    def _tfidf_fallback(self, texts: List[str]) -> np.ndarray:
        """TF-IDF embedding fallback when sentence-transformers unavailable."""
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.decomposition import TruncatedSVD

        vectorizer = TfidfVectorizer(max_features=10000, stop_words="english")
        tfidf_matrix = vectorizer.fit_transform(texts)
        svd = TruncatedSVD(n_components=384)
        embeddings = svd.fit_transform(tfidf_matrix)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-10
        return embeddings / norms

    def _build_bm25_index(self, articles: List[NewsArticle]):
        """Build BM25 sparse index for hybrid retrieval."""
        try:
            from rank_bm25 import BM25Okapi
            tokenized = [
                (a.title + " " + a.content).lower().split()
                for a in articles
            ]
            self.bm25_index = BM25Okapi(tokenized)
            self.bm25_articles = articles
            logger.info("BM25 index built")
        except ImportError:
            logger.warning("rank_bm25 not installed, sparse retrieval disabled")

    def hybrid_retrieve(
        self,
        query: str,
        top_k: int = 10,
        dense_weight: float = 0.6,
        sparse_weight: float = 0.4,
    ) -> List[Tuple[NewsArticle, float]]:
        """
        Hybrid retrieval: dense (semantic) + sparse (BM25) with RRF fusion.
        """
        # Dense retrieval
        dense_results = self._dense_search(query, top_k=top_k * 2)

        # Sparse retrieval (BM25)
        sparse_results = self._sparse_search(query, top_k=top_k * 2)

        # Reciprocal Rank Fusion (RRF)
        rrf_scores: Dict[str, float] = {}
        k = 60  # RRF constant

        for rank, (article, _score) in enumerate(dense_results):
            rrf_scores[article.article_id] = rrf_scores.get(article.article_id, 0) + \
                dense_weight * (1.0 / (k + rank + 1))

        for rank, (article, _score) in enumerate(sparse_results):
            rrf_scores[article.article_id] = rrf_scores.get(article.article_id, 0) + \
                sparse_weight * (1.0 / (k + rank + 1))

        sorted_ids = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)

        results = []
        for article_id, score in sorted_ids[:top_k]:
            if article_id in self.articles_db:
                results.append((self.articles_db[article_id], score))

        return results

    def _dense_search(
        self, query: str, top_k: int = 20,
    ) -> List[Tuple[NewsArticle, float]]:
        """Semantic similarity search."""
        if self.encoder:
            query_emb = self.encoder.encode([query], normalize_embeddings=True)[0]
        else:
            query_emb = self._tfidf_fallback([query])[0]

        if self.store_type == "chromadb":
            results = self.collection.query(
                query_embeddings=[query_emb.tolist()],
                n_results=top_k,
            )
            found = []
            for aid, dist in zip(results["ids"][0], results["distances"][0]):
                if aid in self.articles_db:
                    found.append((self.articles_db[aid], 1.0 - dist))
            return found
        else:
            if self.embeddings_matrix is None or len(self.embeddings_matrix) == 0:
                return []
            scores = self.embeddings_matrix @ query_emb
            top_indices = np.argsort(scores)[::-1][:top_k]
            return [
                (self.articles_db[self.ids_list[i]], float(scores[i]))
                for i in top_indices if self.ids_list[i] in self.articles_db
            ]

    def _sparse_search(
        self, query: str, top_k: int = 20,
    ) -> List[Tuple[NewsArticle, float]]:
        """BM25 sparse retrieval."""
        if not self.bm25_index:
            return []
        tokens = query.lower().split()
        scores = self.bm25_index.get_scores(tokens)
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [
            (self.bm25_articles[i], float(scores[i]))
            for i in top_indices if scores[i] > 0
        ]


# ============================================================
# STEP 4: SENTIMENT & NER ANALYSIS (BERT-based)
# ============================================================

class SupplyChainNLP:
    """
    BERT-based NLP pipeline for sentiment analysis, named entity
    recognition, and supply chain event extraction.
    """

    def __init__(self):
        self.sentiment_model = None
        self.ner_model = None
        self.supply_chain_entities = self._load_sc_entities()

    def _load_sc_entities(self) -> Dict[str, List[str]]:
        """Load supply chain domain entities for recognition."""
        return {
            "disruption_triggers": [
                "shutdown", "closure", "halt", "suspension", "delay",
                "disruption", "shortage", "deficit", "bottleneck", "congestion",
                "strike", "lockout", "embargo", "sanction", "tariff",
                "recall", "bankruptcy", "insolvency", "cyberattack", "breach",
                "flood", "earthquake", "typhoon", "hurricane", "wildfire",
            ],
            "supply_chain_terms": [
                "supply chain", "procurement", "logistics", "freight",
                "inventory", "warehouse", "shipping", "port", "customs",
                "manufacturing", "production", "assembly", "sourcing",
                "supplier", "vendor", "distributor", "carrier", "forwarder",
            ],
            "commodities": [
                "semiconductor", "chip", "lithium", "cobalt", "nickel",
                "rare earth", "steel", "aluminum", "copper", "oil",
                "natural gas", "cotton", "rubber", "plastics", "silicon",
            ],
        }

    def initialize(self):
        """Load transformer models for NLP tasks."""
        try:
            from transformers import pipeline as hf_pipeline

            self.sentiment_model = hf_pipeline(
                "sentiment-analysis",
                model="ProsusAI/finbert",
                return_all_scores=True,
            )
            logger.info("FinBERT sentiment model loaded")

            self.ner_model = hf_pipeline(
                "ner",
                model="dslim/bert-base-NER",
                aggregation_strategy="simple",
            )
            logger.info("BERT NER model loaded")

        except ImportError:
            logger.warning("transformers not installed, using rule-based fallback")

    def analyze_sentiment(self, text: str) -> Dict[str, float]:
        """Financial sentiment analysis using FinBERT."""
        if self.sentiment_model:
            result = self.sentiment_model(text[:512])[0]
            return {r["label"]: round(r["score"], 4) for r in result}
        return self._rule_based_sentiment(text)

    def _rule_based_sentiment(self, text: str) -> Dict[str, float]:
        """Fallback rule-based sentiment when models unavailable."""
        text_lower = text.lower()
        negative_words = {
            "disruption", "delay", "shortage", "loss", "decline", "risk",
            "closure", "shutdown", "bankruptcy", "strike", "crisis",
            "sanctions", "tariff", "recall", "breach", "threat",
        }
        positive_words = {
            "growth", "recovery", "improvement", "expansion", "innovation",
            "partnership", "investment", "surplus", "resilient", "diversified",
        }

        neg_count = sum(1 for w in negative_words if w in text_lower)
        pos_count = sum(1 for w in positive_words if w in text_lower)
        total = neg_count + pos_count + 1

        return {
            "negative": round(neg_count / total, 4),
            "positive": round(pos_count / total, 4),
            "neutral": round(1.0 / total, 4),
        }

    def extract_entities(self, text: str) -> Dict[str, List[str]]:
        """Extract named entities relevant to supply chain analysis."""
        entities = {
            "organizations": [],
            "locations": [],
            "persons": [],
            "commodities": [],
            "disruptions": [],
        }

        if self.ner_model:
            ner_results = self.ner_model(text[:1024])
            for entity in ner_results:
                if entity["entity_group"] == "ORG":
                    entities["organizations"].append(entity["word"])
                elif entity["entity_group"] == "LOC":
                    entities["locations"].append(entity["word"])
                elif entity["entity_group"] == "PER":
                    entities["persons"].append(entity["word"])

        # Domain-specific entity extraction
        text_lower = text.lower()
        for commodity in self.supply_chain_entities["commodities"]:
            if commodity in text_lower:
                entities["commodities"].append(commodity)
        for trigger in self.supply_chain_entities["disruption_triggers"]:
            if trigger in text_lower:
                entities["disruptions"].append(trigger)

        # Deduplicate
        return {k: list(set(v)) for k, v in entities.items()}

    def compute_risk_relevance(
        self,
        article: NewsArticle,
        supplier_context: Optional[Dict] = None,
    ) -> float:
        """Score how relevant an article is to supply chain risk."""
        text = f"{article.title} {article.content}".lower()
        score = 0.0

        # Disruption trigger mentions (high weight)
        triggers = self.supply_chain_entities["disruption_triggers"]
        trigger_hits = sum(1 for t in triggers if t in text)
        score += min(trigger_hits * 0.15, 0.5)

        # Supply chain term density
        sc_terms = self.supply_chain_entities["supply_chain_terms"]
        sc_hits = sum(1 for t in sc_terms if t in text)
        score += min(sc_hits * 0.08, 0.3)

        # Commodity mentions
        commodities = self.supply_chain_entities["commodities"]
        comm_hits = sum(1 for c in commodities if c in text)
        score += min(comm_hits * 0.05, 0.15)

        # Sentiment negativity boost
        sentiment = self.analyze_sentiment(article.title)
        if sentiment.get("negative", 0) > 0.5:
            score += 0.15

        # Recency boost
        days_old = (datetime.now() - article.published_date).days
        if days_old <= 1:
            score += 0.1
        elif days_old <= 7:
            score += 0.05

        # Supplier context matching
        if supplier_context:
            supplier_name = supplier_context.get("name", "").lower()
            supplier_country = supplier_context.get("country", "").lower()
            if supplier_name in text:
                score += 0.2
            if supplier_country in text:
                score += 0.1

        return min(score, 1.0)


# ============================================================
# STEP 5: GPT-4o RISK ASSESSMENT ENGINE
# ============================================================

class GPT4oRiskAnalyzer:
    """
    GPT-4o powered risk assessment with structured output.
    Uses RAG context for grounded, evidence-based analysis.
    """

    def __init__(self, model: str = "gpt-4o"):
        self.model = model
        self.client = None

    def initialize(self):
        """Initialize OpenAI client."""
        try:
            from openai import OpenAI
            self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY", ""))
            logger.info("GPT-4o risk analyzer initialized")
        except ImportError:
            logger.warning("openai package not installed")

    def assess_supplier_risk(
        self,
        supplier_name: str,
        supplier_context: Dict,
        relevant_articles: List[Tuple[NewsArticle, float]],
        historical_alerts: Optional[List[RiskAlert]] = None,
    ) -> List[RiskAlert]:
        """
        Generate structured risk alerts using GPT-4o with RAG context.
        """
        context = self._build_rag_context(relevant_articles)
        historical_context = self._format_historical(historical_alerts or [])

        system_prompt = """You are an expert supply chain risk analyst. Analyze the provided 
news articles and context to assess risks for the specified supplier.

For each identified risk, provide a JSON response with this exact structure:
{
    "alerts": [
        {
            "risk_category": "<geopolitical|financial|operational|regulatory|natural_disaster|cyber_security|labor|environmental|reputational|trade_policy>",
            "severity": "<critical|high|medium|low|info>",
            "title": "Brief risk title",
            "summary": "2-3 sentence risk description",
            "evidence": ["Quote or reference from source article 1", "Reference 2"],
            "affected_products": ["Product/material affected"],
            "recommended_actions": ["Action 1", "Action 2"],
            "confidence_score": 0.85
        }
    ],
    "overall_risk_score": 0.72,
    "risk_trend": "increasing|stable|decreasing",
    "key_insight": "One paragraph strategic insight"
}

Be specific, evidence-based, and actionable. Only flag genuine risks supported by the articles."""

        user_prompt = f"""Analyze supply chain risks for: {supplier_name}

Supplier Context:
- Country: {supplier_context.get('country', 'Unknown')}
- Industry: {supplier_context.get('industry', 'Unknown')}
- Products: {', '.join(supplier_context.get('products', []))}
- Revenue: {supplier_context.get('revenue', 'Unknown')}
- Employee Count: {supplier_context.get('employees', 'Unknown')}

Relevant News Articles (RAG Retrieved):
{context}

Historical Risk Alerts:
{historical_context}

Provide your structured risk assessment."""

        if not self.client:
            return self._mock_assessment(supplier_name, supplier_context)

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                response_format={"type": "json_object"},
                temperature=0.3,
                max_tokens=4000,
            )

            result = json.loads(response.choices[0].message.content)
            return self._parse_alerts(result, supplier_name, supplier_context)

        except Exception as e:
            logger.error(f"GPT-4o risk assessment failed: {e}")
            return self._mock_assessment(supplier_name, supplier_context)

    def generate_executive_brief(
        self,
        risk_profiles: List[SupplierRiskProfile],
        timeframe: str = "weekly",
    ) -> str:
        """Generate executive risk briefing using GPT-4o."""
        profiles_summary = []
        for p in risk_profiles[:20]:
            profiles_summary.append({
                "supplier": p.supplier_name,
                "country": p.country,
                "risk_score": p.overall_risk_score,
                "active_alerts": len(p.active_alerts),
                "top_risks": [
                    a.risk_category.value for a in p.active_alerts[:3]
                ],
            })

        system_prompt = """You are a senior supply chain risk advisor writing an executive 
briefing. Be concise, strategic, and actionable. Focus on the top risks 
that require immediate executive attention."""

        user_prompt = f"""Generate a {timeframe} executive risk briefing for the following 
supplier portfolio:

{json.dumps(profiles_summary, indent=2)}

Include:
1. Executive Summary (3-4 sentences)
2. Top 3 Critical Risks requiring immediate action
3. Emerging trends to watch
4. Recommended strategic actions
5. Risk outlook for next {timeframe} period"""

        if not self.client:
            return self._mock_executive_brief(risk_profiles)

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.4,
                max_tokens=2000,
            )
            return response.choices[0].message.content
        except Exception as e:
            logger.error(f"Executive brief generation failed: {e}")
            return self._mock_executive_brief(risk_profiles)

    def _build_rag_context(
        self, articles: List[Tuple[NewsArticle, float]],
    ) -> str:
        """Format retrieved articles as RAG context for the prompt."""
        context_parts = []
        for i, (article, score) in enumerate(articles[:8], 1):
            context_parts.append(
                f"[Article {i}] (Relevance: {score:.2f})\n"
                f"Title: {article.title}\n"
                f"Source: {article.source} | Date: {article.published_date.strftime('%Y-%m-%d')}\n"
                f"Content: {article.content[:600]}\n"
                f"Sentiment: {article.sentiment_score:.2f}\n"
            )
        return "\n---\n".join(context_parts)

    def _format_historical(self, alerts: List[RiskAlert]) -> str:
        """Format historical alerts as context."""
        if not alerts:
            return "No previous alerts on record."
        parts = []
        for a in alerts[-5:]:
            parts.append(
                f"- [{a.severity.name}] {a.title} ({a.risk_category.value}) "
                f"on {a.created_at.strftime('%Y-%m-%d')}"
            )
        return "\n".join(parts)

    def _parse_alerts(
        self,
        result: Dict,
        supplier_name: str,
        supplier_context: Dict,
    ) -> List[RiskAlert]:
        """Parse GPT-4o JSON response into RiskAlert objects."""
        alerts = []
        for alert_data in result.get("alerts", []):
            try:
                alert = RiskAlert(
                    alert_id=hashlib.md5(
                        f"{supplier_name}_{alert_data['title']}_{datetime.now()}".encode()
                    ).hexdigest()[:16],
                    supplier_id=supplier_context.get("id", "unknown"),
                    supplier_name=supplier_name,
                    risk_category=RiskCategory(alert_data.get("risk_category", "operational")),
                    severity=SeverityLevel[alert_data.get("severity", "medium").upper()],
                    title=alert_data.get("title", "Unnamed Risk"),
                    summary=alert_data.get("summary", ""),
                    evidence=alert_data.get("evidence", []),
                    affected_products=alert_data.get("affected_products", []),
                    recommended_actions=alert_data.get("recommended_actions", []),
                    confidence_score=float(alert_data.get("confidence_score", 0.5)),
                    source_articles=[],
                    expires_at=datetime.now() + timedelta(days=30),
                )
                alerts.append(alert)
            except (KeyError, ValueError) as e:
                logger.warning(f"Failed to parse alert: {e}")
        return alerts

    def _mock_assessment(
        self, supplier_name: str, supplier_context: Dict,
    ) -> List[RiskAlert]:
        """Mock assessment for development/testing."""
        np.random.seed(hash(supplier_name) % 2**32)
        n_alerts = np.random.randint(1, 5)
        alerts = []

        categories = list(RiskCategory)
        severities = list(SeverityLevel)

        for i in range(n_alerts):
            cat = np.random.choice(categories)
            sev = np.random.choice(severities)
            alerts.append(RiskAlert(
                alert_id=hashlib.md5(f"{supplier_name}_{i}".encode()).hexdigest()[:16],
                supplier_id=supplier_context.get("id", "unknown"),
                supplier_name=supplier_name,
                risk_category=cat,
                severity=sev,
                title=f"{cat.value.title()} risk for {supplier_name}",
                summary=f"Elevated {cat.value} risk detected for {supplier_name} "
                        f"in {supplier_context.get('country', 'unknown region')}.",
                evidence=[f"Based on {np.random.randint(2, 8)} recent articles"],
                affected_products=supplier_context.get("products", ["General"])[:2],
                recommended_actions=[
                    "Monitor situation closely",
                    "Identify alternative suppliers",
                    "Review safety stock levels",
                ],
                confidence_score=np.random.uniform(0.5, 0.95),
                source_articles=[],
            ))
        return alerts

    def _mock_executive_brief(self, risk_profiles: List[SupplierRiskProfile]) -> str:
        """Generate mock executive brief."""
        high_risk = [p for p in risk_profiles if p.overall_risk_score > 0.7]
        return (
            f"# Weekly Supply Chain Risk Brief\n\n"
            f"## Executive Summary\n"
            f"Monitoring {len(risk_profiles)} suppliers across the portfolio. "
            f"{len(high_risk)} suppliers flagged as high risk this period. "
            f"Key concerns center on geopolitical tensions and commodity volatility.\n\n"
            f"## Critical Risks\n"
            f"1. Semiconductor supply constraints in East Asia (CRITICAL)\n"
            f"2. Freight rate increases on Asia-Europe routes (+18% MoM)\n"
            f"3. Regulatory changes affecting rare earth exports\n\n"
            f"## Recommended Actions\n"
            f"- Diversify semiconductor sourcing to include EMEA fabs\n"
            f"- Lock in Q3-Q4 freight contracts at current rates\n"
            f"- Increase safety stock for Tier-1 critical components by 15%\n"
        )


# ============================================================
# STEP 6: KNOWLEDGE GRAPH & SUPPLY CHAIN MAPPING
# ============================================================

class SupplyChainKnowledgeGraph:
    """
    Build and query a knowledge graph of supply chain relationships
    extracted from news, SEC filings, and enterprise data.
    """

    def __init__(self):
        self.nodes: Dict[str, Dict] = {}
        self.edges: List[Dict] = []
        self.entity_index: Dict[str, List[str]] = {}

    def add_supplier_node(
        self,
        supplier_id: str,
        name: str,
        country: str,
        industry: str,
        products: List[str],
        tier: int = 1,
        **attributes,
    ):
        """Add a supplier node to the knowledge graph."""
        self.nodes[supplier_id] = {
            "type": "supplier",
            "name": name,
            "country": country,
            "industry": industry,
            "products": products,
            "tier": tier,
            **attributes,
        }
        for product in products:
            self.entity_index.setdefault(product.lower(), []).append(supplier_id)
        self.entity_index.setdefault(country.lower(), []).append(supplier_id)

    def add_relationship(
        self,
        source_id: str,
        target_id: str,
        relationship: str,
        weight: float = 1.0,
        **metadata,
    ):
        """Add a relationship edge between nodes."""
        self.edges.append({
            "source": source_id,
            "target": target_id,
            "relationship": relationship,
            "weight": weight,
            **metadata,
        })

    def find_affected_suppliers(
        self,
        disruption_entity: str,
        max_depth: int = 3,
    ) -> List[Dict]:
        """
        Trace disruption impact through the supply chain graph.
        BFS through relationships to find cascading effects.
        """
        entity_lower = disruption_entity.lower()
        start_nodes = set()

        for key, node_ids in self.entity_index.items():
            if entity_lower in key or key in entity_lower:
                start_nodes.update(node_ids)

        if not start_nodes:
            return []

        visited = set()
        affected = []
        queue = [(node_id, 0) for node_id in start_nodes]

        while queue:
            current_id, depth = queue.pop(0)
            if current_id in visited or depth > max_depth:
                continue
            visited.add(current_id)

            if current_id in self.nodes:
                affected.append({
                    "supplier_id": current_id,
                    "supplier_info": self.nodes[current_id],
                    "cascade_depth": depth,
                    "impact_score": 1.0 / (depth + 1),
                })

            for edge in self.edges:
                if edge["source"] == current_id and edge["target"] not in visited:
                    queue.append((edge["target"], depth + 1))
                elif edge["target"] == current_id and edge["source"] not in visited:
                    queue.append((edge["source"], depth + 1))

        return sorted(affected, key=lambda x: x["impact_score"], reverse=True)

    def compute_network_risk(self, supplier_id: str) -> Dict[str, float]:
        """
        Compute network-based risk metrics for a supplier.
        Considers connectivity, dependency concentration, and geographic spread.
        """
        if supplier_id not in self.nodes:
            return {"error": "Supplier not found"}

        connections = [
            e for e in self.edges
            if e["source"] == supplier_id or e["target"] == supplier_id
        ]

        connected_countries = set()
        connected_industries = set()
        dependency_weights = []

        for edge in connections:
            other_id = (
                edge["target"] if edge["source"] == supplier_id else edge["source"]
            )
            if other_id in self.nodes:
                connected_countries.add(self.nodes[other_id]["country"])
                connected_industries.add(self.nodes[other_id]["industry"])
                dependency_weights.append(edge["weight"])

        geo_diversity = min(len(connected_countries) / 5.0, 1.0)
        industry_diversity = min(len(connected_industries) / 3.0, 1.0)
        avg_dependency = np.mean(dependency_weights) if dependency_weights else 0.5
        concentration_risk = 1.0 - geo_diversity * 0.5 - industry_diversity * 0.5

        return {
            "connectivity_score": len(connections) / max(len(self.edges), 1),
            "geographic_diversity": round(geo_diversity, 3),
            "industry_diversity": round(industry_diversity, 3),
            "concentration_risk": round(concentration_risk, 3),
            "average_dependency_weight": round(avg_dependency, 3),
            "network_risk_score": round(
                concentration_risk * 0.4 + (1 - geo_diversity) * 0.3 +
                avg_dependency * 0.3, 3
            ),
        }

    def build_from_articles(
        self,
        articles: List[NewsArticle],
        nlp: SupplyChainNLP,
    ):
        """Auto-build knowledge graph from article entity extraction."""
        for article in articles:
            entities = nlp.extract_entities(f"{article.title} {article.content}")

            for org in entities["organizations"]:
                org_id = hashlib.md5(org.encode()).hexdigest()[:12]
                if org_id not in self.nodes:
                    locations = entities["locations"]
                    self.add_supplier_node(
                        supplier_id=org_id,
                        name=org,
                        country=locations[0] if locations else "Unknown",
                        industry="Unknown",
                        products=entities["commodities"][:3],
                    )

            orgs = entities["organizations"]
            for i in range(len(orgs)):
                for j in range(i + 1, len(orgs)):
                    self.add_relationship(
                        source_id=hashlib.md5(orgs[i].encode()).hexdigest()[:12],
                        target_id=hashlib.md5(orgs[j].encode()).hexdigest()[:12],
                        relationship="co-mentioned",
                        weight=0.5,
                        source_article=article.article_id,
                    )

        logger.info(
            f"Knowledge graph built: {len(self.nodes)} nodes, {len(self.edges)} edges"
        )


# ============================================================
# MAIN PIPELINE ORCHESTRATOR
# ============================================================

class SupplyChainRiskPipeline:
    """
    End-to-end pipeline orchestrating all components:
    News Ingestion → Embedding → RAG Retrieval → NLP Analysis →
    GPT-4o Assessment → Knowledge Graph → Alert Generation
    """

    def __init__(self, config: Optional[Dict] = None):
        self.ingestion = NewsIngestionEngine(config)
        self.rag = SupplyChainRAG()
        self.nlp = SupplyChainNLP()
        self.gpt4o = GPT4oRiskAnalyzer()
        self.knowledge_graph = SupplyChainKnowledgeGraph()
        self.supplier_profiles: Dict[str, SupplierRiskProfile] = {}

    def initialize(self):
        """Initialize all pipeline components."""
        logger.info("Initializing Supply Chain Risk Pipeline...")
        self.rag.initialize()
        self.nlp.initialize()
        self.gpt4o.initialize()
        logger.info("Pipeline ready")

    def run_full_pipeline(
        self,
        suppliers: List[Dict],
        use_synthetic: bool = True,
        n_synthetic_articles: int = 5000,
    ) -> Dict[str, Any]:
        """
        Execute the full risk analysis pipeline.

        Args:
            suppliers: List of supplier dicts with name, country, products, etc.
            use_synthetic: If True, generate synthetic news for development
            n_synthetic_articles: Number of synthetic articles to generate

        Returns:
            Complete risk analysis results
        """
        logger.info(f"Running pipeline for {len(suppliers)} suppliers")
        results = {"timestamp": datetime.now().isoformat(), "suppliers": {}}

        # Step 1: Ingest news
        if use_synthetic:
            articles = self.ingestion.generate_synthetic_news(n_synthetic_articles)
        else:
            articles = []
            for feed in self.ingestion.config["rss_feeds"]:
                articles.extend(self.ingestion.ingest_from_rss(feed))
            for keyword in self.ingestion.config["supply_chain_keywords"][:5]:
                articles.extend(self.ingestion.ingest_from_newsapi(keyword))

        logger.info(f"Total articles ingested: {len(articles)}")

        # Step 2: NLP analysis on all articles
        for article in articles:
            sentiment = self.nlp.analyze_sentiment(article.title)
            article.sentiment_score = sentiment.get("negative", 0) - \
                sentiment.get("positive", 0)

        # Step 3: Embed and index articles
        self.rag.embed_articles(articles)

        # Step 4: Build knowledge graph
        self.knowledge_graph.build_from_articles(articles[:1000], self.nlp)

        # Step 5: Analyze each supplier
        for supplier in suppliers:
            supplier_name = supplier["name"]
            logger.info(f"Analyzing supplier: {supplier_name}")

            # RAG retrieval for this supplier
            query = (
                f"{supplier_name} {supplier.get('country', '')} "
                f"{' '.join(supplier.get('products', [])[:3])} supply chain risk"
            )
            relevant_articles = self.rag.hybrid_retrieve(query, top_k=10)

            # Score relevance
            scored_articles = []
            for article, retrieval_score in relevant_articles:
                relevance = self.nlp.compute_risk_relevance(article, supplier)
                article.relevance_score = relevance
                scored_articles.append((article, retrieval_score * 0.5 + relevance * 0.5))

            scored_articles.sort(key=lambda x: x[1], reverse=True)

            # GPT-4o risk assessment
            alerts = self.gpt4o.assess_supplier_risk(
                supplier_name=supplier_name,
                supplier_context=supplier,
                relevant_articles=scored_articles[:8],
            )

            # Network risk from knowledge graph
            network_risk = self.knowledge_graph.compute_network_risk(
                hashlib.md5(supplier_name.encode()).hexdigest()[:12]
            )

            # Build risk profile
            overall_score = self._compute_overall_risk(alerts, network_risk)
            profile = SupplierRiskProfile(
                supplier_id=supplier.get("id", supplier_name),
                supplier_name=supplier_name,
                country=supplier.get("country", "Unknown"),
                overall_risk_score=overall_score,
                risk_breakdown={
                    cat.value: np.mean([
                        a.confidence_score for a in alerts
                        if a.risk_category == cat
                    ]) if any(a.risk_category == cat for a in alerts) else 0.0
                    for cat in RiskCategory
                },
                active_alerts=alerts,
                sentiment_trend=[
                    a.sentiment_score for a, _ in scored_articles[:20]
                ],
                news_volume_trend=[len(scored_articles)],
            )
            self.supplier_profiles[supplier_name] = profile

            results["suppliers"][supplier_name] = {
                "overall_risk_score": round(overall_score, 3),
                "n_alerts": len(alerts),
                "top_risk": alerts[0].risk_category.value if alerts else "none",
                "sentiment_avg": round(
                    np.mean([a.sentiment_score for a, _ in scored_articles[:10]])
                    if scored_articles else 0, 3
                ),
                "network_risk": network_risk,
            }

        # Step 6: Generate executive brief
        all_profiles = list(self.supplier_profiles.values())
        results["executive_brief"] = self.gpt4o.generate_executive_brief(all_profiles)
        results["total_alerts"] = sum(
            len(p.active_alerts) for p in all_profiles
        )
        results["high_risk_suppliers"] = [
            p.supplier_name for p in all_profiles if p.overall_risk_score > 0.7
        ]

        logger.info(
            f"Pipeline complete: {results['total_alerts']} alerts, "
            f"{len(results['high_risk_suppliers'])} high-risk suppliers"
        )
        return results

    def _compute_overall_risk(
        self,
        alerts: List[RiskAlert],
        network_risk: Dict[str, float],
    ) -> float:
        """Compute weighted overall risk score."""
        if not alerts:
            return network_risk.get("network_risk_score", 0.3)

        severity_weights = {
            SeverityLevel.CRITICAL: 1.0,
            SeverityLevel.HIGH: 0.8,
            SeverityLevel.MEDIUM: 0.5,
            SeverityLevel.LOW: 0.3,
            SeverityLevel.INFO: 0.1,
        }

        alert_scores = [
            severity_weights[a.severity] * a.confidence_score for a in alerts
        ]
        alert_risk = min(np.mean(alert_scores) + 0.1 * len(alerts), 1.0)
        net_risk = network_risk.get("network_risk_score", 0.5)

        return round(alert_risk * 0.7 + net_risk * 0.3, 3)


# ============================================================
# DEMO EXECUTION
# ============================================================

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # Define supplier portfolio
    suppliers = [
        {
            "id": "SUP001", "name": "TSMC",
            "country": "Taiwan", "industry": "Semiconductor",
            "products": ["chips", "wafers", "advanced processors"],
            "revenue": "$75B", "employees": "73,000",
        },
        {
            "id": "SUP002", "name": "Samsung Electronics",
            "country": "South Korea", "industry": "Electronics",
            "products": ["memory chips", "displays", "batteries"],
            "revenue": "$240B", "employees": "270,000",
        },
        {
            "id": "SUP003", "name": "BASF",
            "country": "Germany", "industry": "Chemicals",
            "products": ["industrial chemicals", "plastics", "coatings"],
            "revenue": "$87B", "employees": "111,000",
        },
        {
            "id": "SUP004", "name": "Foxconn",
            "country": "Taiwan", "industry": "Manufacturing",
            "products": ["electronics assembly", "components", "PCBs"],
            "revenue": "$215B", "employees": "800,000",
        },
        {
            "id": "SUP005", "name": "Vale S.A.",
            "country": "Brazil", "industry": "Mining",
            "products": ["iron ore", "nickel", "copper"],
            "revenue": "$44B", "employees": "67,000",
        },
    ]

    # Run pipeline
    pipeline = SupplyChainRiskPipeline()
    pipeline.initialize()

    results = pipeline.run_full_pipeline(
        suppliers=suppliers,
        use_synthetic=True,
        n_synthetic_articles=5000,
    )

    # Display results
    print("\n" + "=" * 60)
    print("SUPPLY CHAIN RISK ANALYSIS RESULTS")
    print("=" * 60)
    print(f"Timestamp: {results['timestamp']}")
    print(f"Total Alerts: {results['total_alerts']}")
    print(f"High-Risk Suppliers: {results['high_risk_suppliers']}")

    for name, data in results["suppliers"].items():
        print(f"\n--- {name} ---")
        print(f"  Overall Risk Score: {data['overall_risk_score']}")
        print(f"  Active Alerts: {data['n_alerts']}")
        print(f"  Top Risk Category: {data['top_risk']}")
        print(f"  Average Sentiment: {data['sentiment_avg']}")

    print("\n" + "=" * 60)
    print("EXECUTIVE BRIEF")
    print("=" * 60)
    print(results["executive_brief"])
