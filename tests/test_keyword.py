from manual_assistant.ingest import build_chunks
from manual_assistant.keyword import BM25Index, tokenize
from manual_assistant.models import Section
from manual_assistant.store import VectorStore, embedding_text


def test_tokenize_keeps_keywords_numbers_and_names_whole():
    tokens = tokenize("Use *CLOAD with ccx_2.21 and FEM_ConstraintFixed at 9.81 m/s².")
    assert "*cload" in tokens
    assert "ccx_2.21" in tokens
    assert "fem_constraintfixed" in tokens
    assert "9.81" in tokens


def test_tokenize_also_yields_parts_of_joined_tokens():
    tokens = tokenize("*CLOAD FEM_ConstraintFixed")
    assert {"cload", "fem", "constraintfixed"} <= set(tokens)


def test_sentence_final_period_is_not_part_of_token():
    assert tokenize("It writes *BOUNDARY.") == ["it", "writes", "*boundary", "boundary"]


def test_lowercase_star_keyword_matches_uppercase_chunk():
    index = BM25Index(
        ["a", "b"],
        ["Apply a concentrated force with *CLOAD on a node.", "Fix a face in all directions."],
    )
    assert [chunk_id for chunk_id, _ in index.search("*cload", top_k=5)] == ["a"]


def test_rare_term_outweighs_common_terms():
    index = BM25Index(
        ["common", "rare", "x", "y"],
        ["node node node node force", "node *CLOAD card", "node mesh", "node solver"],
    )
    hits = index.search("node *cload", top_k=2)
    assert hits[0][0] == "rare"
    assert hits[0][1] > hits[1][1]


def test_repeats_saturate():
    index = BM25Index(["x1", "x10", "other"], ["mesh", " ".join(["mesh"] * 10), "solver"])
    scores = dict(index.search("mesh", top_k=3))
    assert scores["x10"] < 2 * scores["x1"]


def test_shorter_chunk_wins_with_same_count():
    index = BM25Index(
        ["short", "long", "other"],
        ["gmsh mesher", "gmsh " + " ".join(f"filler{i}" for i in range(30)), "solver"],
    )
    assert index.search("gmsh", top_k=2)[0][0] == "short"


def test_question_words_do_not_outrank_the_keyword():
    """'do'/'does' are rare in manuals; a short chunk full of them must not win."""
    index = BM25Index(
        ["techdraw", "cload", "x", "y"],
        [
            "Do not drag objects; this does not work. Do not copy them.",
            "The CLOAD card applies a concentrated force to a node of the mesh in a step.",
            "Mesh the part with Gmsh.",
            "Pad the sketch.",
        ],
    )
    assert index.search("What does the CLOAD keyword do?", top_k=1)[0][0] == "cload"


def test_no_match_returns_nothing():
    index = BM25Index(["a"], ["Fix a face."])
    assert index.search("abaqus", top_k=5) == []


def test_index_built_from_stored_chunks_finds_section_heading(fake_embedder):
    """The heading '*CLOAD' is only in the section name, not the chunk text."""
    sections = [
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
    ]
    store = VectorStore(None, "test_keyword", fake_embedder)
    store.reset()
    store.add(build_chunks(sections, size=200, overlap=20))

    chunks = store.chunks()
    index = BM25Index([c.id for c in chunks], [embedding_text(c) for c in chunks])
    (chunk_id, _), *_ = index.search("What does the *CLOAD keyword do?", top_k=5)
    assert next(c for c in chunks if c.id == chunk_id).url == "u1"
