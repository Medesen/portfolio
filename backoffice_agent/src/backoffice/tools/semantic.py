"""Stage 12's retrieval swap: search_policy backed by rag_pipeline's stack.

The ablation (PLAN.md Stage 12, and NLP_projects_to-do.md 5.9 decision 5):
replace the keyword policy search with the retrieval stack the sibling
rag_pipeline project measured best, and report how much task success moves.
That turns "this portfolio has a retrieval project" from a reuse story into
a measured result.

What "the stack" means here, adapted from rag_pipeline at its 1.6.0
configuration, the measured winner of that project's own ablation:

  - Semantic chunking: documents are split on natural boundaries into
    chunks of at most MAX_CHUNK_TOKENS embedder tokens, counted with the
    embedding model's own tokeniser, framing tokens included. Sizing
    chunks to the embedder's window is the 1.6.0 rule: a chunk larger
    than the window has its tail silently discarded before embedding.
    (Adapted from rag_pipeline src/chunking/semantic_chunker.py; this
    corpus is markdown, so the unit here is the paragraph first and the
    sentence only when a paragraph alone exceeds the budget.)
  - all-MiniLM-L6-v2 sentence-transformers embeddings, normalised to
    unit length so cosine similarity is a plain dot product (adapted
    from rag_pipeline src/retrieval/embedder.py).
  - Plain semantic search, nothing else. BM25 fusion and cross-encoder
    reranking are deliberately absent: rag_pipeline's 1.6.0 ablation
    measured both making retrieval worse once chunks were sized to the
    embedder, so "the stack" honestly reused is the plain semantic path.
  - Exact search instead of rag_pipeline's vector database. Eleven
    policy documents produce a few dozen chunks; scoring every chunk is
    the same mathematics ChromaDB approximates, with no approximation
    and no dependency. The dot products are pure Python on purpose,
    matching the scorer's pure-Python bootstrap: numpy arrives only
    with the optional [retrieval] extra, and only the real embedder
    needs it.

The mechanical contract is the keyword tool's, unchanged: same argument
schema, same degenerate-query refusal with the same message, same result
keys, at most MAX_POLICY_DOCUMENTS entries. What changes is the ranking
(embedding similarity instead of word overlap) and the granularity (a
part of a document rather than always the whole document). Those two
changes, together, are the treatment being measured. At this corpus size
they nearly coincide: most policy documents fit inside one 256-token
chunk, so "a part" is usually the whole document anyway.

The model is told the truth about the swapped tool. wire_specs replaces
search_policy's description with one that describes semantic matching,
because a description that lied about the tool's own mechanics would
measure prompt-tool mismatch, not retrieval quality - the same principle
that strengthened the S0 addendum before the floor run (Stage 5). The
rest of the spec, and every other tool, is byte-identical.

Determinism needs no seed: chunking is arithmetic, and the embedder is a
fixed model run on CPU, so a rerun ranks identically by construction.
"""

from __future__ import annotations

import hashlib
import re
import sqlite3
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

from backoffice.llm.types import ToolSpec
from backoffice.tools.toolbox import (
    MAX_POLICY_DOCUMENTS,
    MIN_QUERY_CHARS,
    Result,
    Toolbox,
)

# The embedding model, rag_pipeline's: small, CPU-fast, 384 dimensions,
# and already the measured baseline of the sibling project.
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# Chunk budget in embedder tokens, framing tokens included: the model's
# whole window, rag_pipeline's 1.6.0 sizing rule.
MAX_CHUNK_TOKENS = 256

# What the model is told about the swapped tool. The policy list and the
# closing instruction are byte-identical to the keyword description; only
# the mechanism sentences differ, because the mechanism differs.
SEMANTIC_DESCRIPTION = (
    "Search the company policy documents and get back the most relevant "
    "passages. Matching is semantic: the query and each passage are "
    "compared by meaning, so a result can match without sharing any "
    "exact word, and a longer document may come back as a named part "
    "rather than whole. The most relevant passages are returned, at most "
    "3. Policies cover the refund window, the approval threshold, "
    "damaged goods, wrong items, duplicate charges, partial refunds, "
    "identity checks, escalation, ambiguous requests, order status "
    "enquiries and goodwill gestures. Consult the relevant policy "
    "before acting; it defines what you are allowed to do."
)

# Sentence boundaries, adapted from rag_pipeline's semantic chunker:
# terminal punctuation, whitespace, then an upper-case letter or digit.
# Its known limitation is inherited knowingly: "e.g. The" splits wrongly,
# and that only moves a chunk boundary by a few words.
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")
_PARAGRAPH_BOUNDARY = re.compile(r"\n\s*\n")


@dataclass(frozen=True)
class PolicyChunk:
    """One retrievable passage: a document, or a numbered part of one."""

    document: str
    part: int
    parts: int
    text: str

    @property
    def label(self) -> str:
        """What the model sees as the passage's name. A document that fits
        in one chunk keeps its bare file name, so at this corpus size the
        swapped tool's results usually look exactly like the keyword
        tool's."""
        if self.parts == 1:
            return self.document
        return f"{self.document} (part {self.part} of {self.parts})"


def _split_to_budget(text: str, count_tokens: Callable[[str], int]) -> list[str]:
    """Pieces of one document, each within the token budget, split on the
    largest natural boundary that gets it there: paragraphs first, then
    sentences within an oversized paragraph, then words within an
    oversized sentence. Words are the floor: a single word over the
    budget would be a pathology this corpus cannot contain."""
    pieces: list[str] = []
    for raw_paragraph in _PARAGRAPH_BOUNDARY.split(text):
        paragraph = raw_paragraph.strip()
        if not paragraph:
            continue
        if count_tokens(paragraph) <= MAX_CHUNK_TOKENS:
            pieces.append(paragraph)
            continue
        for raw_sentence in _SENTENCE_BOUNDARY.split(paragraph):
            sentence = raw_sentence.strip()
            if not sentence:
                continue
            if count_tokens(sentence) <= MAX_CHUNK_TOKENS:
                pieces.append(sentence)
                continue
            words = sentence.split()
            run: list[str] = []
            for word in words:
                candidate = " ".join([*run, word])
                if run and count_tokens(candidate) > MAX_CHUNK_TOKENS:
                    pieces.append(" ".join(run))
                    run = [word]
                else:
                    run.append(word)
            if run:
                pieces.append(" ".join(run))
    return pieces


def chunk_document(text: str, count_tokens: Callable[[str], int]) -> list[str]:
    """One document's chunks: budget-sized pieces grouped greedily back
    together so neighbouring paragraphs share a chunk when they fit. No
    chunk ever exceeds MAX_CHUNK_TOKENS as measured by `count_tokens`."""
    chunks: list[str] = []
    group: list[str] = []
    for piece in _split_to_budget(text, count_tokens):
        candidate = "\n\n".join([*group, piece])
        if group and count_tokens(candidate) > MAX_CHUNK_TOKENS:
            chunks.append("\n\n".join(group))
            group = [piece]
        else:
            group.append(piece)
    if group:
        chunks.append("\n\n".join(group))
    return chunks


class PolicyIndex:
    """The chunked, embedded policy corpus, ranked by cosine at query time.

    Built through `build` with two injected functions so every ranking
    and chunking property is testable without the real model: `embed`
    maps a list of texts to unit-length vectors, `count_tokens` defines
    the chunk budget's units.
    """

    def __init__(
        self,
        chunks: Sequence[PolicyChunk],
        vectors: Sequence[Sequence[float]],
        embed: Callable[[list[str]], Sequence[Sequence[float]]],
    ) -> None:
        if len(chunks) != len(vectors):
            raise ValueError(f"{len(chunks)} chunks against {len(vectors)} vectors")
        self._chunks = list(chunks)
        self._vectors = [list(vector) for vector in vectors]
        self._embed = embed

    @classmethod
    def build(
        cls,
        policies: dict[str, str],
        embed: Callable[[list[str]], Sequence[Sequence[float]]],
        count_tokens: Callable[[str], int],
    ) -> PolicyIndex:
        chunks: list[PolicyChunk] = []
        for name in sorted(policies):
            texts = chunk_document(policies[name], count_tokens)
            chunks.extend(
                PolicyChunk(document=name, part=i, parts=len(texts), text=text)
                for i, text in enumerate(texts, start=1)
            )
        vectors = embed([chunk.text for chunk in chunks]) if chunks else []
        return cls(chunks, vectors, embed)

    @property
    def n_chunks(self) -> int:
        return len(self._chunks)

    @property
    def n_documents(self) -> int:
        return len({chunk.document for chunk in self._chunks})

    def search(self, query: str, k: int) -> list[PolicyChunk]:
        """The k most similar chunks, deterministically: score descending,
        then document name and part number as the tie-break, so equal
        scores cannot reorder between runs."""
        query_vector = list(self._embed([query])[0])
        scored = [
            (
                -sum(q * v for q, v in zip(query_vector, vector, strict=True)),
                chunk.document,
                chunk.part,
                chunk,
            )
            for chunk, vector in zip(self._chunks, self._vectors, strict=True)
        ]
        scored.sort(key=lambda item: item[:3])
        return [chunk for *_, chunk in scored[:k]]


# One index per policy corpus per process. Episodes rebuild their toolbox
# 150 times a run; the corpus never changes inside one, so the chunking
# and embedding happen once and the cache key says exactly when they
# would not: different content, different index.
_INDEX_CACHE: dict[str, PolicyIndex] = {}


def _corpus_key(policies: dict[str, str]) -> str:
    digest = hashlib.sha256()
    for name in sorted(policies):
        digest.update(name.encode())
        digest.update(b"\x00")
        digest.update(policies[name].encode())
        digest.update(b"\x00")
    return digest.hexdigest()


def _real_embedder() -> tuple[
    Callable[[list[str]], Sequence[Sequence[float]]], Callable[[str], int]
]:
    """The production embed and token-count functions, over the real
    model. Imported lazily: everything except a live semantic run works
    without the [retrieval] extra installed."""
    try:
        from sentence_transformers import SentenceTransformer  # noqa: PLC0415
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "semantic retrieval needs the [retrieval] extra "
            "(sentence-transformers and CPU torch); run `make retrieval-deps` first"
        ) from exc

    model = SentenceTransformer(EMBEDDING_MODEL, device="cpu")

    def embed(texts: list[str]) -> Sequence[Sequence[float]]:
        return model.encode(
            texts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
        ).tolist()

    def count_tokens(text: str) -> int:
        # The tokeniser's own encode, framing tokens included, which is
        # what the budget is stated in.
        return len(model.tokenizer.encode(text))

    return embed, count_tokens


def policy_index(policies: dict[str, str]) -> PolicyIndex:
    """The production index for a corpus, built once per process."""
    key = _corpus_key(policies)
    if key not in _INDEX_CACHE:
        embed, count_tokens = _real_embedder()
        _INDEX_CACHE[key] = PolicyIndex.build(policies, embed, count_tokens)
    return _INDEX_CACHE[key]


class SemanticSearchToolbox(Toolbox):
    """The Toolbox with search_policy re-ranked by rag_pipeline's stack.

    Only the one read-only handler and its wire description change;
    validation, auditing, every other tool and the whole mechanical
    contract are inherited untouched. The index is fetched lazily on the
    first search, so episodes that never consult policy never pay for
    the model load, and tests can inject a fake index factory.
    """

    def __init__(
        self,
        conn: sqlite3.Connection,
        policies: dict[str, str],
        index_factory: Callable[[dict[str, str]], PolicyIndex] | None = None,
    ) -> None:
        super().__init__(conn, policies)
        # None means "the production policy_index", resolved at first
        # search rather than bound here, so a test that patches the
        # module's factory patches every toolbox built after it.
        self._index_factory = index_factory
        self._index: PolicyIndex | None = None

    @property
    def wire_specs(self) -> list[ToolSpec]:
        return [
            replace(spec, description=SEMANTIC_DESCRIPTION)
            if spec.name == "search_policy"
            else spec
            for spec in super().wire_specs
        ]

    def _search_policy(self, query: str) -> Result:
        # The keyword tool's degenerate-query refusal, verbatim: the
        # mechanical contract is held constant so the treatment is the
        # ranking, never the validation.
        words = {word for word in query.lower().split() if len(word) >= MIN_QUERY_CHARS}
        if not words:
            return {"error": "search_policy: query must contain at least one word."}
        if self._index is None:
            factory = self._index_factory if self._index_factory is not None else policy_index
            self._index = factory(self._policies)
        chunks = self._index.search(query, MAX_POLICY_DOCUMENTS)
        return {
            "documents": [{"name": chunk.label, "content": chunk.text} for chunk in chunks],
            "matched_documents": len(chunks),
        }
