"""Offline retrieval evaluation harness for the Agentic RAG corpus."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Protocol, runtime_checkable

TOKEN_RE = re.compile(r"[a-z0-9_]+")
STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "do", "does",
        "for", "from", "how", "in", "is", "it", "of", "on", "or", "should",
        "such", "the", "to", "what", "which", "with",
    }
)
DEFAULT_CORPUS_DIR = Path("mcp")
DEFAULT_GOLDEN_PATH = Path("evals/golden_queries.jsonl")


@dataclass(frozen=True)
class EvalQuery:
    """Single golden evaluation query with expected topic stems."""

    query_id: str
    question: str
    expected_topics: tuple[str, ...]


@dataclass(frozen=True)
class RetrievedDoc:
    """Ranked retrieval candidate returned by any retriever implementation."""

    doc_id: str
    topic: str
    score: float


@dataclass(frozen=True)
class QueryEvalResult:
    """Evaluation outcome for one golden query."""

    query_id: str
    hit_at_k: bool
    recall_at_k: float
    reciprocal_rank: float
    latency_ms: float
    retrieved_topics: tuple[str, ...]


@dataclass(frozen=True)
class EvalSummary:
    """Aggregated benchmark metrics across all golden queries."""

    total_queries: int
    top_k: int
    hit_rate_at_k: float
    mean_recall_at_k: float
    mrr: float
    p50_latency_ms: float
    p95_latency_ms: float
    results: tuple[QueryEvalResult, ...]

    def __len__(self) -> int:
        return self.total_queries

    def __iter__(self) -> Iterator[QueryEvalResult]:
        return iter(self.results)


@runtime_checkable
class RetrieverProtocol(Protocol):
    """Abstract retriever contract supporting lexical or vector backends."""

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedDoc]:
        """Return top-k ranked documents for a query."""


def tokenize(text: str) -> list[str]:
    """Extract lowercase alphanumeric non-stopword tokens for lexical scoring."""
    return [tok for tok in TOKEN_RE.findall(text.lower()) if tok not in STOPWORDS]


def topic_from_filename(path: Path) -> str:
    """Strip numeric index prefix from curated MCP markdown filenames."""
    return re.sub(r"^\d+_", "", path.stem).lower()


def iter_markdown_corpus(corpus_dir: Path) -> Iterator[tuple[str, str, list[str]]]:
    """Lazily yield (doc_id, topic, tokens) tuples for markdown files."""
    for path in sorted(corpus_dir.glob("*.md")):
        if path.name.lower() == "readme.md":
            continue
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            content = handle.read()
        topic = topic_from_filename(path)
        title_boost = f"{topic.replace('_', ' ')} " * 4
        yield path.name, topic, tokenize(title_boost + content)


def iter_golden_queries(golden_path: Path) -> Iterator[EvalQuery]:
    """Lazily stream golden evaluation records from a JSONL file."""
    with golden_path.open("r", encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {golden_path}:{line_no}") from exc
            yield EvalQuery(
                query_id=str(payload["query_id"]),
                question=str(payload["question"]),
                expected_topics=tuple(t.lower() for t in payload["expected_topics"]),
            )


class BM25Retriever:
    """Deterministic BM25 lexical baseline retriever with zero external weights."""

    def __init__(self, corpus_dir: Path, **options: Any) -> None:
        self._k1: float = float(options.get("k1", 1.5))
        self._b: float = float(options.get("b", 0.75))
        self._docs: list[tuple[str, str, Counter[str], int]] = []
        self._df: Counter[str] = Counter()
        self._index_corpus(corpus_dir)

    def __len__(self) -> int:
        return len(self._docs)

    def _index_corpus(self, corpus_dir: Path) -> None:
        total_len = 0
        for doc_id, topic, tokens in iter_markdown_corpus(corpus_dir):
            counts = Counter(tokens)
            self._docs.append((doc_id, topic, counts, len(tokens)))
            total_len += len(tokens)
            for term in counts:
                self._df[term] += 1
        self._avgdl = total_len / max(1, len(self._docs))

    def _score_doc(self, q_tokens: list[str], counts: Counter[str], doc_len: int) -> float:
        n_docs = len(self._docs)
        score = 0.0
        for term in q_tokens:
            freq = counts.get(term, 0)
            if freq == 0:
                continue
            df = self._df.get(term, 0)
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            denom = freq + self._k1 * (1.0 - self._b + self._b * (doc_len / self._avgdl))
            score += idf * (freq * (self._k1 + 1.0)) / denom
        return score

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedDoc]:
        q_tokens = tokenize(query)
        scored = [
            RetrievedDoc(doc_id=doc_id, topic=topic, score=self._score_doc(q_tokens, counts, dlen))
            for doc_id, topic, counts, dlen in self._docs
        ]
        scored.sort(key=lambda item: (-item.score, item.doc_id))
        unique: list[RetrievedDoc] = []
        seen_topics: set[str] = set()
        for doc in scored:
            if doc.topic in seen_topics:
                continue
            seen_topics.add(doc.topic)
            unique.append(doc)
            if len(unique) >= top_k:
                break
        return unique


def compute_recall_at_k(retrieved_topics: Iterable[str], expected_topics: Iterable[str]) -> float:
    """Compute recall against expected topic labels (deduplicated)."""
    expected = set(expected_topics)
    if not expected:
        return 0.0
    matched = expected.intersection(set(retrieved_topics))
    return len(matched) / len(expected)


def compute_reciprocal_rank(retrieved_topics: Iterable[str], expected_topics: Iterable[str]) -> float:
    """Compute Reciprocal Rank (1/rank) of the first relevant retrieved topic."""
    expected = set(expected_topics)
    for rank, topic in enumerate(retrieved_topics, start=1):
        if topic in expected:
            return 1.0 / rank
    return 0.0


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return ordered[idx]


def evaluate_queries(
    retriever: RetrieverProtocol,
    queries: Iterable[EvalQuery],
    **options: Any,
) -> EvalSummary:
    """Run retrieval evaluation and dispatch optional post-eval report sinks."""
    top_k = int(options.get("top_k", 3))
    sinks: Iterable[Callable[[EvalSummary], None]] = options.get("report_sinks") or ()
    per_query: list[QueryEvalResult] = []
    for item in queries:
        per_query.append(_evaluate_single(retriever, item, top_k))
    summary = _aggregate_results(per_query, top_k)
    for sink in sinks:
        sink(summary)
    return summary


def _evaluate_single(retriever: RetrieverProtocol, item: EvalQuery, top_k: int) -> QueryEvalResult:
    start = time.perf_counter()
    hits = retriever.retrieve(item.question, top_k=top_k)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    topics = tuple(doc.topic for doc in hits)
    rr = compute_reciprocal_rank(topics, item.expected_topics)
    recall = compute_recall_at_k(topics, item.expected_topics)
    return QueryEvalResult(
        query_id=item.query_id,
        hit_at_k=rr > 0.0,
        recall_at_k=recall,
        reciprocal_rank=rr,
        latency_ms=round(elapsed_ms, 3),
        retrieved_topics=topics,
    )


def _aggregate_results(results: list[QueryEvalResult], top_k: int) -> EvalSummary:
    total = len(results)
    if total == 0:
        return EvalSummary(0, top_k, 0.0, 0.0, 0.0, 0.0, 0.0, ())
    latencies = [r.latency_ms for r in results]
    return EvalSummary(
        total_queries=total,
        top_k=top_k,
        hit_rate_at_k=round(sum(1 for r in results if r.hit_at_k) / total, 4),
        mean_recall_at_k=round(sum(r.recall_at_k for r in results) / total, 4),
        mrr=round(sum(r.reciprocal_rank for r in results) / total, 4),
        p50_latency_ms=round(_percentile(latencies, 50.0), 3),
        p95_latency_ms=round(_percentile(latencies, 95.0), 3),
        results=tuple(results),
    )


def json_file_sink(output_path: Path) -> Callable[[EvalSummary], None]:
    """Create a post-evaluation sink that persists metrics as JSON."""

    def _write(summary: EvalSummary) -> None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as handle:
            json.dump(asdict(summary), handle, indent=2)

    return _write


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for offline retrieval benchmarking."""
    parser = argparse.ArgumentParser(description="Run offline RAG retrieval evaluation.")
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS_DIR)
    parser.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN_PATH)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--min-hit-rate", type=float, default=0.0)
    parser.add_argument("--out-json", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Thin CLI entrypoint executing evaluation and optional CI quality gate."""
    args = parse_args(argv)
    retriever = BM25Retriever(args.corpus)
    sinks = (json_file_sink(args.out_json),) if args.out_json else ()
    summary = evaluate_queries(
        retriever,
        iter_golden_queries(args.golden),
        top_k=args.top_k,
        report_sinks=sinks,
    )
    print(
        f"Queries={summary.total_queries} | Top-K={summary.top_k} | "
        f"Hit@{summary.top_k}={summary.hit_rate_at_k:.2%} | "
        f"Recall@{summary.top_k}={summary.mean_recall_at_k:.2%} | "
        f"MRR={summary.mrr:.4f} | p50={summary.p50_latency_ms:.2f}ms | "
        f"p95={summary.p95_latency_ms:.2f}ms"
    )
    if summary.hit_rate_at_k < args.min_hit_rate:
        print(
            f"GATE FAILED: Hit@{summary.top_k} {summary.hit_rate_at_k:.2%} "
            f"< min {args.min_hit_rate:.2%}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
