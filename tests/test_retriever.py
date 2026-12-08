import pytest
from langchain_core.documents import Document

from rag_pdf import EmptyDocumentError, IndexNotBuiltError
from rag_pdf.retriever import HybridRetriever, Reranker, Tokenizer

from .conftest import HashEmbeddings, OverlapScorer


def _chunks(texts):
    return [
        Document(page_content=t, metadata={"page": i, "chunk_id": i}) for i, t in enumerate(texts)
    ]


class TestTokenizer:
    def test_lowercases_and_strips_punctuation(self):
        assert Tokenizer()("Mine Safety Disclosures!") == ["mine", "safety", "disclosures"]

    def test_drops_stop_words(self):
        assert Tokenizer()("Where is the company's HQ?") == ["company", "hq"]


class TestHybridRetriever:
    def test_search_before_build(self, config):
        with pytest.raises(IndexNotBuiltError):
            HybridRetriever(HashEmbeddings(), config).search("anything")

    def test_build_with_no_chunks(self, config):
        with pytest.raises(EmptyDocumentError):
            HybridRetriever(HashEmbeddings(), config).build([])

    def test_keyword_match_ranks_first(self, config):
        retriever = HybridRetriever(HashEmbeddings(), config)
        retriever.build(_chunks(["apples and pears", "mine safety disclosures", "cars and trucks"]))
        assert retriever.size == 3
        assert retriever.search("Mine Safety")[0].page_content == "mine safety disclosures"

    def test_results_are_unique(self, config):
        retriever = HybridRetriever(HashEmbeddings(), config)
        retriever.build(_chunks(["alpha beta", "beta gamma", "gamma delta"]))
        ids = [d.metadata["chunk_id"] for d in retriever.search("beta")]
        assert len(ids) == len(set(ids))

    def test_bm25_only_weighting(self, config):
        cfg = config.model_copy(update={"vector_weight": 0.0})
        retriever = HybridRetriever(HashEmbeddings(), cfg)
        # BM25 needs a few documents: with two, a word in one of them gets an IDF of 0
        retriever.build(
            _chunks(
                [
                    "unrelated text",
                    "revenue table 94,827",
                    "risk factors",
                    "board of directors",
                    "cash flows",
                ]
            )
        )
        assert retriever.search("revenue")[0].metadata["chunk_id"] == 1


class TestReranker:
    def test_empty_candidates(self):
        assert Reranker("unused", model=OverlapScorer()).rank(["q"], [], 3) == []

    def test_orders_by_score_and_truncates(self):
        docs = _chunks(["nothing here", "revenue", "total revenue 2025"])
        ranked = Reranker("unused", model=OverlapScorer()).rank(["total revenue 2025"], docs, 2)
        assert [d.metadata["chunk_id"] for d in ranked] == [2, 1]

    def test_a_bad_rewrite_cannot_push_out_the_original_best_match(self):
        # Query A (the user's question) ranks doc 0 first; query B (a poor rewrite) prefers
        # doc 1. Rank fusion must keep doc 0 in the results rather than letting B take over.
        docs = _chunks(["a1 a2 a3", "b1 b2 b3 b4", "b1 b2 b3", "zzz"])
        ranked = Reranker("unused", model=OverlapScorer()).rank(
            ["a1 a2 a3", "b1 b2 b3 b4"], docs, 2
        )
        assert 0 in [d.metadata["chunk_id"] for d in ranked]

    def test_search_weight_keeps_a_top_search_result_the_reranker_dislikes(self):
        # doc 0 came first from hybrid search (say, a table of numbers) but shares no
        # words with the query, so the reranker alone ranks it last
        docs = _chunks(["x y z", "revenue", "2025", "revenue 2025 a", "revenue b"])
        reranker = Reranker("unused", model=OverlapScorer())

        def top3(weight: float) -> list[int]:
            ranked = reranker.rank(["revenue 2025"], docs, 3, search_weight=weight)
            return [d.metadata["chunk_id"] for d in ranked]

        assert 0 not in top3(0.0)
        assert 0 in top3(1.0)
