"""BM25 keyword search over the stored chunks, written out in full (no library)."""

import math
import re
from collections import Counter

# A word, optionally with a leading '*' (CalculiX keywords such as *CLOAD), and joined by
# '.' or '_' to the next word (9.81, ccx_2.21, FEM_ConstraintFixed). A trailing '.' that
# ends a sentence is not part of the token because a word must follow it.
TOKEN = re.compile(r"\*?[a-z0-9]+(?:[._][a-z0-9]+)*")

# Question words are rare in manuals, which are written as instructions, so their IDF is
# high ('what' 3.8, 'do' 3.1, close to 'cload' 4.1) and short chunks containing them win.
# Dropped from queries only; chunks are indexed unchanged.
QUERY_STOPWORDS = {
    "what", "which", "who", "when", "where", "why", "how", "does", "do", "did",
    "is", "are", "can", "should", "i", "the", "a", "an",
}  # fmt: skip


def tokenize(text: str) -> list[str]:
    """Lowercase tokens; '*cload' also yields 'cload', 'fem_constraintfixed' its parts."""
    tokens = []
    for token in TOKEN.findall(text.lower()):
        tokens.append(token)
        parts = [p for p in re.split(r"[*._]", token) if p]
        if parts != [token]:
            tokens.extend(parts)
    return tokens


def identifiers(text: str) -> set[str]:
    """Whole tokens that look like code names: *cload, ccx_2.21, fem_constraintfixed, 9.81."""
    return {token for token in TOKEN.findall(text.lower()) if re.search(r"[*._]", token)}


class BM25Index:
    def __init__(self, ids: list[str], texts: list[str], k1: float = 1.5, b: float = 0.75):
        self._ids = ids
        self._k1 = k1  # how fast repeats of a term stop adding score
        self._b = b  # how strongly long chunks are penalised (0 = not at all, 1 = fully)
        self._tfs = [Counter(tokenize(text)) for text in texts]  # term counts per chunk
        self._lengths = [sum(tf.values()) for tf in self._tfs]
        self._avg_length = sum(self._lengths) / max(1, len(self._lengths)) or 1.0
        n = len(texts)
        df = Counter(term for tf in self._tfs for term in tf)  # chunks containing each term
        # IDF(t) = ln(1 + (N - df + 0.5) / (df + 0.5)): high for rare terms, near 0 for
        # terms in almost every chunk, never negative.
        self._idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def search(self, query: str, top_k: int) -> list[tuple[str, float]]:
        """The ``top_k`` (chunk id, BM25 score) pairs with a score above 0, best first."""
        terms = set(tokenize(query)) - QUERY_STOPWORDS
        k1, b = self._k1, self._b
        scored = []
        for chunk_id, tf, length in zip(self._ids, self._tfs, self._lengths, strict=True):
            # score = sum over query terms of IDF(t) * f*(k1+1) / (f + k1*(1 - b + b*len/avg))
            # f*(k1+1)/(f + k1*...) grows with f but levels off at k1+1 (term saturation);
            # the len/avg factor makes a long chunk need more repeats for the same score.
            norm = k1 * (1 - b + b * length / self._avg_length)
            score = sum(self._idf[t] * tf[t] * (k1 + 1) / (tf[t] + norm) for t in terms if t in tf)
            if score > 0:
                scored.append((chunk_id, round(score, 4)))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:top_k]
