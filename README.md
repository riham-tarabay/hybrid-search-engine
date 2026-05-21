"""
Mini Search Engine → Semantic → Hybrid Search
==============================================
Progressive retrieval system:
  Stage 1: BM25 keyword search (Okapi BM25)
  Stage 2: Dense semantic search (Sentence-BERT + FAISS)
  Stage 3: Hybrid search with Reciprocal Rank Fusion (RRF)

Author: Portfolio Project 09
"""

import numpy as np
import json
import math
import time
from pathlib import Path
from typing import Optional
from collections import defaultdict
import re
import string

try:
    from sentence_transformers import SentenceTransformer
    HAS_ST = True
except ImportError:
    HAS_ST = False
    print("⚠️  sentence-transformers not found. Run: pip install sentence-transformers")

try:
    import faiss
    HAS_FAISS = True
except ImportError:
    HAS_FAISS = False
    print("⚠️  FAISS not found. Run: pip install faiss-cpu")

try:
    from rank_bm25 import BM25Okapi
    HAS_BM25 = True
except ImportError:
    HAS_BM25 = False
    print("⚠️  rank-bm25 not found. Run: pip install rank-bm25")


# ─── Text Utilities ───────────────────────────────────────────────────────────

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "is", "it", "this", "that", "was", "are", "be", "as",
    "by", "from", "about", "which", "when", "who", "how", "what", "where",
}

def tokenize(text: str) -> list[str]:
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    tokens = text.split()
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]


# ─── BM25 Retriever ───────────────────────────────────────────────────────────

class BM25Retriever:
    """
    Okapi BM25 keyword retrieval.
    Score(D, Q) = Σ IDF(q) * (f(q,D) * (k1+1)) / (f(q,D) + k1*(1-b+b*|D|/avgdl))
    """
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.corpus: list[dict] = []
        self.tokenized: list[list[str]] = []
        self.bm25 = None

    def index(self, documents: list[dict]) -> None:
        """Index a list of documents with 'id', 'title', 'text' fields."""
        self.corpus = documents
        self.tokenized = [tokenize(d["text"] + " " + d.get("title", "")) for d in documents]
        if HAS_BM25:
            self.bm25 = BM25Okapi(self.tokenized, k1=self.k1, b=self.b)
        else:
            self._build_manual_index()
        print(f"✅ BM25 index built: {len(documents)} documents")

    def _build_manual_index(self):
        """Fallback manual BM25 implementation."""
        N = len(self.tokenized)
        df = defaultdict(int)
        for tokens in self.tokenized:
            for t in set(tokens):
                df[t] += 1
        self.idf = {t: math.log((N - df[t] + 0.5) / (df[t] + 0.5) + 1) for t in df}
        self.avgdl = np.mean([len(t) for t in self.tokenized])

    def _manual_bm25_score(self, query_tokens: list[str], doc_tokens: list[str]) -> float:
        score = 0.0
        tf = defaultdict(int)
        for t in doc_tokens:
            tf[t] += 1
        dl = len(doc_tokens)
        for t in query_tokens:
            if t not in self.idf:
                continue
            f = tf[t]
            score += self.idf[t] * (f * (self.k1 + 1)) / (
                f + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
            )
        return score

    def search(self, query: str, top_k: int = 10) -> list[dict]:
        query_tokens = tokenize(query)
        if HAS_BM25 and self.bm25:
            scores = self.bm25.get_scores(query_tokens)
        else:
            scores = [self._manual_bm25_score(query_tokens, t) for t in self.tokenized]

        ranked = np.argsort(scores)[::-1][:top_k]
        return [
            {**self.corpus[i], "score": float(scores[i]), "rank": r + 1}
            for r, i in enumerate(ranked) if scores[i] > 0
        ]


# ─── Dense Semantic Retriever ─────────────────────────────────────────────────

class SemanticRetriever:
    """
    Dense retrieval using Sentence-BERT embeddings + FAISS ANN index.
    Uses cosine similarity in embedding space.
    """
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = None
        self.index = None
        self.corpus: list[dict] = []

    def _load_model(self):
        if self.model is None:
            print(f"  Loading embedding model: {self.model_name}...")
            self.model = SentenceTransformer(self.model_name)

    def index_documents(self, documents: list[dict], batch_size: int = 64) -> None:
        if not HAS_ST or not HAS_FAISS:
            print("⚠️  Skipping semantic indexing (missing dependencies)")
            return
        self._load_model()
        self.corpus = documents
        texts = [d["text"] + " " + d.get("title", "") for d in documents]
        embeddings = self.model.encode(texts, batch_size=batch_size,
                                        show_progress_bar=True, normalize_embeddings=True)
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)  # Inner product = cosine sim (normalized)
        self.index.add(embeddings.astype("float32"))
        print(f"✅ FAISS index built: {len(documents)} docs, dim={dim}")

    def search(self, query: str, top_k: int = 10) -> list[dict]:
        if not HAS_ST or not HAS_FAISS or self.model is None:
            return []
        q_emb = self.model.encode([query], normalize_embeddings=True).astype("float32")
        scores, indices = self.index.search(q_emb, top_k)
        return [
            {**self.corpus[idx], "score": float(scores[0][r]), "rank": r + 1}
            for r, idx in enumerate(indices[0]) if idx >= 0
        ]


# ─── Hybrid Search (RRF Fusion) ───────────────────────────────────────────────

class HybridSearchEngine:
    """
    Hybrid retrieval using Reciprocal Rank Fusion (RRF):
    RRF(d) = Σ 1 / (k + rank_i(d))  where k=60 (RRF constant)
    """
    def __init__(self, rrf_k: int = 60, alpha: float = 0.5):
        self.bm25 = BM25Retriever()
        self.semantic = SemanticRetriever()
        self.rrf_k = rrf_k
        self.alpha = alpha  # blend weight (0=BM25 only, 1=semantic only)
        self.corpus: list[dict] = []

    def build_index(self, documents: list[dict]) -> None:
        self.corpus = documents
        print("\n🔨 Building BM25 index...")
        self.bm25.index(documents)
        print("\n🔨 Building Semantic index...")
        self.semantic.index_documents(documents)

    def _rrf_fusion(self, bm25_results: list[dict], sem_results: list[dict]) -> list[dict]:
        scores = defaultdict(float)
        doc_map = {}

        for r in bm25_results:
            doc_id = r["id"]
            scores[doc_id] += (1 - self.alpha) / (self.rrf_k + r["rank"])
            doc_map[doc_id] = r

        for r in sem_results:
            doc_id = r["id"]
            scores[doc_id] += self.alpha / (self.rrf_k + r["rank"])
            if doc_id not in doc_map:
                doc_map[doc_id] = r

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [
            {**doc_map[doc_id], "rrf_score": score, "rank": r + 1}
            for r, (doc_id, score) in enumerate(ranked)
        ]

    def search(self, query: str, top_k: int = 10, mode: str = "hybrid") -> list[dict]:
        """Search with mode: 'bm25', 'semantic', or 'hybrid'."""
        t0 = time.time()

        if mode == "bm25":
            results = self.bm25.search(query, top_k * 2)[:top_k]
        elif mode == "semantic":
            results = self.semantic.search(query, top_k * 2)[:top_k]
        else:
            bm25_r = self.bm25.search(query, top_k * 3)
            sem_r = self.semantic.search(query, top_k * 3)
            results = self._rrf_fusion(bm25_r, sem_r)[:top_k]

        latency = (time.time() - t0) * 1000
        return results, latency

    def benchmark(self, queries: list[dict]) -> dict:
        """Compare all three modes across queries."""
        modes = ["bm25", "semantic", "hybrid"]
        results = {m: [] for m in modes}
        latencies = {m: [] for m in modes}

        for q in queries:
            for mode in modes:
                res, lat = self.search(q["query"], top_k=10, mode=mode)
                relevant = set(q.get("relevant_ids", []))
                hits = sum(1 for r in res[:5] if r["id"] in relevant)
                results[mode].append(hits / max(len(relevant), 1))
                latencies[mode].append(lat)

        return {
            m: {
                "precision@5": np.mean(results[m]),
                "avg_latency_ms": np.mean(latencies[m]),
            }
            for m in modes
        }


# ─── Demo Corpus ──────────────────────────────────────────────────────────────

SAMPLE_CORPUS = [
    {"id": "1", "title": "Introduction to Machine Learning",
     "text": "Machine learning is a branch of AI that allows systems to learn from data without explicit programming. Common algorithms include linear regression, decision trees, and neural networks."},
    {"id": "2", "title": "Deep Learning and Neural Networks",
     "text": "Deep learning uses artificial neural networks with many layers. Convolutional neural networks excel at image recognition while recurrent networks handle sequential data like text."},
    {"id": "3", "title": "Natural Language Processing",
     "text": "NLP enables computers to understand human language. Key tasks include sentiment analysis, named entity recognition, machine translation, and question answering."},
    {"id": "4", "title": "Computer Vision Applications",
     "text": "Computer vision teaches machines to interpret visual information. Applications include object detection, image segmentation, facial recognition, and medical imaging."},
    {"id": "5", "title": "Retrieval Augmented Generation (RAG)",
     "text": "RAG systems combine information retrieval with language model generation. They retrieve relevant documents then use an LLM to generate accurate, grounded answers."},
    {"id": "6", "title": "Transformer Architecture",
     "text": "Transformers use self-attention mechanisms to process sequences. BERT, GPT, and T5 are transformer models that revolutionized NLP tasks with pre-training and fine-tuning."},
    {"id": "7", "title": "Reinforcement Learning",
     "text": "RL trains agents to make decisions by maximizing cumulative reward. Applications include game playing, robotics, and recommendation systems."},
    {"id": "8", "title": "Data Preprocessing and Feature Engineering",
     "text": "Data preparation is critical for ML success. Feature engineering involves creating meaningful inputs, handling missing values, encoding categoricals, and scaling numerical features."},
    {"id": "9", "title": "Model Evaluation Metrics",
     "text": "Evaluating ML models requires appropriate metrics. Accuracy, precision, recall, F1-score for classification. MSE, MAE, R² for regression. ROC-AUC for ranking problems."},
    {"id": "10", "title": "MLOps and Production Deployment",
     "text": "MLOps covers the deployment and monitoring of ML models. Includes CI/CD pipelines, model versioning, A/B testing, drift detection, and observability dashboards."},
]


# ─── CLI / Main ───────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  HYBRID SEARCH ENGINE: BM25 → Semantic → Hybrid")
    print("=" * 60)

    engine = HybridSearchEngine()
    engine.build_index(SAMPLE_CORPUS)

    queries = [
        "How do neural networks learn from data?",
        "What is RAG and how does it work?",
        "deploying machine learning models to production",
    ]

    for query in queries:
        print(f"\n🔍 Query: '{query}'")
        print("─" * 50)
        for mode in ["bm25", "semantic", "hybrid"]:
            results, latency = engine.search(query, top_k=3, mode=mode)
            label = mode.upper().ljust(10)
            print(f"\n  [{label}] ({latency:.1f}ms)")
            for r in results[:3]:
                score_key = "rrf_score" if mode == "hybrid" else "score"
                score = r.get(score_key, 0)
                print(f"    {r['rank']}. {r['title']} (score: {score:.4f})")


if __name__ == "__main__":
    main()
