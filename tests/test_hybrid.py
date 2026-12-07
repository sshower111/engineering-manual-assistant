from dataclasses import replace

import pytest
from fakes import chunk

from manual_assistant.assistant import gate_signal
from manual_assistant.hybrid import HybridRetriever, build_retriever, rrf_fuse
from manual_assistant.ingest import build_chunks
from manual_assistant.models import Section
from manual_assistant.store import VectorStore

# --- Reciprocal Rank Fusion


def test_rrf_rewards_ids_found_by_both_searches():
    fused = rrf_fuse([["a", "b", "c"], ["c", "d"]], k=60)
    # c: 1/63 + 1/61 beats a: 1/61 alone, even though a is first in one list.
    assert [i for i, _ in fused] == ["c", "a", "b", "d"]
    assert fused[0][1] == pytest.approx(1 / 63 + 1 / 61)


def test_rrf_ties_keep_the_first_ranking_order():
    fused = rrf_fuse([["vec"], ["kw"]])
    assert [i for i, _ in fused] == ["vec", "kw"]


def test_rrf_uses_ranks_not_scores():
    """Same ranks give the same fused scores, whatever the underlying scores were."""
    assert rrf_fuse([["a", "b"]]) == rrf_fuse([["a", "b"]])
    assert rrf_fuse([["a", "b"], []]) == rrf_fuse([["a", "b"]])


# --- Hybrid retriever

SECTIONS = [
    Section(
        "calculix",
        "CCX",
        "*CLOAD",
        "u1",
        "This card applies a concentrated force to a node that is not fixed by a constraint.",
    ),
    Section(
        "freecad",
        "PartDesign Pad",
        "Usage",
        "u2",
        "The pad tool extrudes a sketch or a face of the body into a solid along a path.",
    ),
    Section(
        "freecad",
        "FEM ConstraintFixed",
        "Usage",
        "u3",
        "Select a face and fix it so that it cannot move in any direction during the analysis.",
    ),
]


@pytest.fixture
def store(fake_embedder):
    store = VectorStore(None, "test_hybrid", fake_embedder)
    store.reset()
    store.add(build_chunks(SECTIONS, size=200, overlap=20))
    return store


def test_hybrid_hits_keep_cosine_and_add_bm25_and_rank(store):
    hits = HybridRetriever(store).search("What does *CLOAD do?", top_k=3)

    assert hits[0].url == "u1"
    assert hits[0].bm25_score is not None and hits[0].bm25_score > 0
    assert [h.fused_rank for h in hits] == [1, 2, 3]
    vector = {h.id: h.score for h in store.search("What does *CLOAD do?", top_k=3)}
    for hit in hits:
        assert hit.score == pytest.approx(vector[hit.id], abs=1e-3)


def test_keyword_only_hit_gets_its_cosine_computed(store):
    """With one candidate per search, the keyword hit can be missing from the vector list."""
    query = "pad *CLOAD"
    vector_top = store.search(query, top_k=1)[0]
    hits = HybridRetriever(store, candidates=1).search(query, top_k=2)
    keyword_only = [h for h in hits if h.id != vector_top.id]

    assert keyword_only and keyword_only[0].bm25_score is not None
    expected = {h.id: h.score for h in store.search(query, top_k=3)}
    assert keyword_only[0].score == pytest.approx(expected[keyword_only[0].id], abs=1e-3)


def test_build_retriever_rejects_unknown_mode(store):
    assert build_retriever(store, "vector") is store
    with pytest.raises(ValueError):
        build_retriever(store, "bm25")


# --- Gate 1


def keyword_hit(id, score, text, bm25=5.0):
    return replace(chunk(id, score, text), bm25_score=bm25)


def test_gate_passes_on_cosine():
    assert gate_signal("How do I fix a face?", [chunk("a", 0.30), chunk("b", 0.6)], 0.45) == (
        "cosine"
    )


def test_gate_passes_on_exact_keyword_match_below_threshold():
    hits = [keyword_hit("a", 0.37, "The *CLOAD card applies a concentrated force.")]
    assert gate_signal("What does the *CLOAD keyword do?", hits, 0.45) == "keyword:*cload"


def test_gate_ignores_keyword_match_in_vector_mode():
    """Vector hits carry no BM25 score, so vector mode keeps the old cosine-only gate."""
    hits = [chunk("a", 0.37, "The *CLOAD card applies a concentrated force.")]
    assert gate_signal("What does the *CLOAD keyword do?", hits, 0.45) is None


def test_gate_refuses_plain_words_below_threshold():
    """A rare plain word ('Abaqus') is not an identifier, so it cannot open the gate."""
    hits = [keyword_hit("a", 0.40, "CalculiX input decks are compatible with Abaqus.")]
    assert gate_signal("Maximum elements in Abaqus/Standard?", hits, 0.45) is None


def test_gate_refuses_identifier_missing_from_hits():
    hits = [keyword_hit("a", 0.40, "The *BOUNDARY card fixes degrees of freedom.")]
    assert gate_signal("What does *CLOAD do?", hits, 0.45) is None
