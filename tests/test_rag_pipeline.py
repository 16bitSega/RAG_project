"""Self-contained Arrange-Act-Assert unit tests for the Agentic RAG pipeline."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from evals.retrieval_eval import (  # noqa: E402
    BM25Retriever,
    EvalQuery,
    EvalSummary,
    compute_recall_at_k,
    compute_reciprocal_rank,
    evaluate_queries,
    json_file_sink,
    topic_from_filename,
)
from scripts.merge_chunks import iter_jsonl, merge_manifests, validate_record  # noqa: E402
from scripts.normalize_all import (  # noqa: E402
    build_breadcrumbs,
    chunk_text,
    extract_tags,
    normalize_text,
    split_markdown,
)


class TestNormalizationPipeline(unittest.TestCase):
    """Unit tests for text normalization, markdown splitting, and chunking."""

    def test_normalize_text_joins_hyphenated_line_breaks(self) -> None:
        raw = "Retriev-\nal augmented   generation\r\n\r\n\r\nNext paragraph."

        result = normalize_text(raw)

        self.assertEqual(result, "Retrieval augmented generation\n\nNext paragraph.")

    def test_chunk_text_preserves_overlap_and_windows_large_paragraphs(self) -> None:
        paragraph_a = "A" * 120
        paragraph_b = "B" * 120
        oversized = "C" * 500
        text = f"{paragraph_a}\n\n{paragraph_b}\n\n{oversized}"

        chunks = chunk_text(text, target_chars=180, overlap_chars=30)

        self.assertGreaterEqual(len(chunks), 3)
        self.assertTrue(all(len(c) <= 360 for c in chunks))
        self.assertIn("A" * 20, chunks[1])

    def test_split_markdown_groups_h1_sections_and_prunes_short_stubs(self) -> None:
        long_intro = "Overview text explaining MCP client-server architecture. " * 6
        long_details = "Deep dive covering OAuth 2.1 tokens and transport safety. " * 6
        md = f"# Intro\n\n{long_intro}\n\n# Short\n\nTiny.\n\n# Details\n\n{long_details}"

        sections = split_markdown(md)

        self.assertEqual(len(sections), 2)
        self.assertEqual(sections[0]["title"], "Intro")
        self.assertEqual(sections[1]["title"], "Details")

    def test_extract_tags_and_breadcrumbs(self) -> None:
        tags = extract_tags(
            "FAISS vector search with embeddings and retrieval.",
            title="RAG Architecture",
            section_title="Vector Indexing",
            max_tags=4,
        )
        full_crumbs = build_breadcrumbs("MCP Spec", "Authorization")
        book_only = build_breadcrumbs("MCP Spec", None)

        self.assertLessEqual(len(tags), 4)
        self.assertIn("faiss", tags)
        self.assertEqual(full_crumbs, "Book: MCP Spec > Section: Authorization")
        self.assertEqual(book_only, "Book: MCP Spec")


class TestChunkMergingAndValidation(unittest.TestCase):
    """Unit tests for JSONL streaming, schema validation, and manifest merging."""

    def test_validate_record_rejects_missing_required_fields(self) -> None:
        incomplete = {"chunk_id": "c1", "doc_id": "d1", "doc_title": "Title"}

        with self.assertRaises(RuntimeError):
            validate_record(incomplete, "chunks.jsonl")

    def test_iter_jsonl_streams_valid_records_and_skips_blank_lines(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "sample.jsonl"
            path.write_text(
                '{"chunk_id":"1","doc_id":"d","doc_title":"T","text":"hello"}\n\n'
                '{"chunk_id":"2","doc_id":"d","doc_title":"T","text":"world"}\n',
                encoding="utf-8",
            )

            records = list(iter_jsonl(str(path)))

            self.assertEqual(len(records), 2)
            self.assertEqual(records[1]["text"], "world")

    def test_merge_manifests_deduplicates_documents_by_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            m1 = Path(tmpdir) / "m1.json"
            m2 = Path(tmpdir) / "m2.json"
            m1.write_text(
                json.dumps({"documents": [{"id": "doc_a", "title": "First"}]}),
                encoding="utf-8",
            )
            m2.write_text(
                json.dumps(
                    {
                        "documents": [
                            {"id": "doc_a", "title": "Duplicate"},
                            {"id": "doc_b", "title": "Second"},
                        ]
                    }
                ),
                encoding="utf-8",
            )

            merged = merge_manifests([str(m1), str(m2)])

            ids = [doc["id"] for doc in merged["documents"]]
            self.assertEqual(ids, ["doc_a", "doc_b"])
            self.assertEqual(merged["documents"][0]["title"], "First")


class TestRetrievalEvaluationHarness(unittest.TestCase):
    """Unit tests for offline BM25 retrieval scoring and quality metrics."""

    def test_metric_helpers_handle_ranked_and_empty_inputs(self) -> None:
        self.assertEqual(compute_reciprocal_rank(["a", "b", "c"], ["b"]), 0.5)
        self.assertEqual(compute_reciprocal_rank(["a", "c"], ["b"]), 0.0)
        self.assertEqual(compute_recall_at_k(["a", "b"], ["b", "c"]), 0.5)
        self.assertEqual(compute_recall_at_k(["a"], []), 0.0)
        self.assertEqual(topic_from_filename(Path("04_lifecycle.md")), "lifecycle")

    def test_evaluate_queries_ranks_relevant_docs_and_writes_json_sink(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            corpus = Path(tmpdir) / "corpus"
            corpus.mkdir()
            (corpus / "01_authorization.md").write_text(
                "# Authorization\nOAuth 2.1 tokens protect MCP server endpoints.",
                encoding="utf-8",
            )
            (corpus / "02_pagination.md").write_text(
                "# Pagination\nCursor based pagination splits long list responses.",
                encoding="utf-8",
            )
            report_path = Path(tmpdir) / "eval_report.json"
            retriever = BM25Retriever(corpus)
            queries = [
                EvalQuery("q1", "How does OAuth 2.1 authorization work?", ("authorization",)),
                EvalQuery("q2", "How does cursor pagination split lists?", ("pagination",)),
            ]

            summary = evaluate_queries(
                retriever,
                queries,
                top_k=1,
                report_sinks=(json_file_sink(report_path),),
            )

            self.assertIsInstance(summary, EvalSummary)
            self.assertEqual(len(summary), 2)
            self.assertEqual(summary.hit_rate_at_k, 1.0)
            self.assertEqual(summary.mrr, 1.0)
            self.assertTrue(report_path.exists())
            saved = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["hit_rate_at_k"], 1.0)

    def test_bm25_retriever_deduplicates_identical_topics_in_top_k(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            corpus = Path(tmpdir) / "corpus"
            corpus.mkdir()
            (corpus / "01_tools.md").write_text("# Tools\nMCP tool schemas.", encoding="utf-8")
            (corpus / "02_tools.md").write_text("# Tools\nMCP tool schemas copy.", encoding="utf-8")
            (corpus / "03_roots.md").write_text("# Roots\nMCP filesystem roots.", encoding="utf-8")
            retriever = BM25Retriever(corpus)

            hits = retriever.retrieve("MCP tool schemas and roots", top_k=2)

            topics = [hit.topic for hit in hits]
            self.assertEqual(len(topics), 2)
            self.assertEqual(len(set(topics)), 2)


if __name__ == "__main__":
    unittest.main()
