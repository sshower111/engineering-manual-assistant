"""Print the top retrieved chunks for a query (retrieval only, no LLM).

Usage: python -m manual_assistant.search "How do I fix a face in FEM?" [--mode hybrid]
"""

import argparse

from manual_assistant.assistant import gate_signal
from manual_assistant.config import get_settings
from manual_assistant.embeddings import SentenceTransformerEmbedder
from manual_assistant.hybrid import build_retriever
from manual_assistant.store import VectorStore


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", nargs="+")
    parser.add_argument("--top-k", type=int, default=settings.top_k)
    parser.add_argument("--collection", default=settings.collection_name)
    parser.add_argument("--mode", choices=["vector", "hybrid"], default=settings.retrieval_mode)
    args = parser.parse_args()

    store = VectorStore(
        settings.chroma_dir, args.collection, SentenceTransformerEmbedder(settings.embedding_model)
    )
    retriever = build_retriever(store, args.mode)
    for query in args.query:
        print(f"\n=== {query}  [{args.mode}]")
        hits = retriever.search(query, args.top_k)
        for hit in hits:
            snippet = hit.text[:160].replace("\n", " ")
            bm25 = "" if hit.bm25_score is None else f"  bm25 {hit.bm25_score:.2f}"
            print(
                f"{hit.score:.3f}{bm25}  {hit.title} > {hit.section}\n"
                f"       {hit.url}\n       {snippet}…"
            )
        gate = gate_signal(query, hits, settings.min_score)
        print(f"Gate 1 (min_score {settings.min_score}): {gate or 'refused'}")


if __name__ == "__main__":
    main()
