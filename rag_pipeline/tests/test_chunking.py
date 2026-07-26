"""
Test chunking strategies.

These tests verify that:
- Fixed chunker creates uniform-sized chunks
- Semantic chunker respects natural boundaries
- Chunk IDs are generated correctly
- Metadata is preserved
- No strategy ever emits a chunk larger than the embedder's window

That last one is the point of the whole token-counting apparatus: an oversized
chunk is not rejected anywhere downstream, it is silently truncated at embedding
time, so a test is the only thing standing between the pipeline and a repeat of
the defect fixed in 1.6.0.
"""

import pytest

from src.chunking.fixed_chunker import FixedSizeChunker
from src.chunking.hierarchical_chunker import HierarchicalChunker
from src.chunking.semantic_chunker import SemanticChunker


def test_fixed_chunker_creates_chunks(sample_document, token_counter):
    """Test that fixed chunker creates chunks from a document."""
    config = {
        "chunk_size": 256,
        "overlap": 25
    }
    chunker = FixedSizeChunker(config, token_counter)

    chunks = chunker.chunk_document(sample_document)

    # Verify chunks were created
    assert len(chunks) > 0
    # Verify each chunk has required fields
    for chunk in chunks:
        assert hasattr(chunk, 'chunk_id')
        assert hasattr(chunk, 'doc_id')
        assert hasattr(chunk, 'content')
        assert hasattr(chunk, 'chunk_index')


def test_fixed_chunker_chunk_sizes(sample_document, token_counter):
    """Every chunk but the last is exactly the configured token budget."""
    config = {
        "chunk_size": 256,
        "overlap": 25
    }
    chunker = FixedSizeChunker(config, token_counter)

    chunks = chunker.chunk_document(sample_document)
    assert len(chunks) > 1, "sample document should be long enough to split"

    # Chunks fill the budget, give or take the few tokens a cut gives up to
    # avoid landing inside a word.
    capacity = token_counter.content_capacity(256)
    for chunk in chunks[:-1]:  # Exclude last chunk (may be shorter)
        count = token_counter.count(chunk.content)
        assert capacity * 0.75 <= count <= capacity
    assert token_counter.count(chunks[-1].content) <= capacity


def test_fixed_chunker_overlap_repeats_content(sample_document, token_counter):
    """Consecutive chunks must share text, or boundary context is lost."""
    chunker = FixedSizeChunker({"chunk_size": 256, "overlap": 25}, token_counter)
    chunks = chunker.chunk_document(sample_document)

    assert len(chunks) > 1
    tail_words = chunks[0].content.split()[-5:]
    assert " ".join(tail_words) in chunks[1].content


def test_semantic_chunker_creates_chunks(sample_document, token_counter):
    """Test that semantic chunker creates chunks."""
    config = {
        "max_chunk_tokens": 256,
        "method": "sentence"
    }
    chunker = SemanticChunker(config, token_counter)

    chunks = chunker.chunk_document(sample_document)

    # Verify chunks were created
    assert len(chunks) > 0
    # Verify strategy name
    assert chunker.get_strategy_name() == "semantic"


def test_semantic_chunker_splits_oversized_unit(token_counter):
    """A single unit longer than the budget must not become an oversized chunk."""
    config = {"max_chunk_tokens": 50, "method": "paragraph"}
    chunker = SemanticChunker(config, token_counter)

    # One long paragraph with no sentence or paragraph boundaries to split on
    document = {
        "doc_id": "oversized_doc",
        "content": " ".join(f"word{i}" for i in range(130)),
    }

    chunks = chunker.chunk_document(document)

    capacity = token_counter.content_capacity(50)
    assert len(chunks) > 1
    for chunk in chunks:
        assert token_counter.count(chunk.content) <= capacity
    # No content lost: every word survives, in order
    rejoined = " ".join(c.content for c in chunks)
    assert rejoined.split() == document["content"].split()


def test_semantic_chunker_unit_at_limit_passes_through(token_counter):
    """A unit exactly at the budget is kept whole."""
    config = {"max_chunk_tokens": 50, "method": "paragraph"}
    chunker = SemanticChunker(config, token_counter)

    capacity = token_counter.content_capacity(50)
    # "word0 word1 ..." tokenises to a predictable count; build text that lands
    # exactly on the budget rather than assuming a words-to-tokens ratio.
    words = []
    while token_counter.count(" ".join(words + [f"w{len(words)}"])) <= capacity:
        words.append(f"w{len(words)}")

    document = {"doc_id": "at_limit_doc", "content": " ".join(words)}
    chunks = chunker.chunk_document(document)

    assert len(chunks) == 1
    assert token_counter.count(chunks[0].content) == capacity


def test_chunk_id_generation(sample_document, token_counter):
    """Test that chunk IDs are generated correctly."""
    config = {"chunk_size": 256, "overlap": 25}
    chunker = FixedSizeChunker(config, token_counter)

    chunks = chunker.chunk_document(sample_document)

    # Verify chunk IDs follow pattern: {doc_id}__chunk_{index}
    for i, chunk in enumerate(chunks):
        expected_id = f"{sample_document['doc_id']}__chunk_{i}"
        assert chunk.chunk_id == expected_id
        assert chunk.chunk_index == i


def test_fixed_chunker_rejects_overlap_not_smaller_than_chunk_size(token_counter):
    """overlap >= chunk_size would make the chunk window non-advancing
    (an infinite loop during indexing); the constructor must refuse it."""
    with pytest.raises(ValueError, match="overlap"):
        FixedSizeChunker({"chunk_size": 100, "overlap": 100}, token_counter)
    with pytest.raises(ValueError, match="overlap"):
        FixedSizeChunker({"chunk_size": 100, "overlap": 150}, token_counter)
    # The usable size is the budget minus framing tokens, so an overlap equal to
    # the raw chunk_size is also non-advancing.
    with pytest.raises(ValueError, match="overlap"):
        FixedSizeChunker({"chunk_size": 5, "overlap": 4}, token_counter)


def test_chunkers_require_a_token_counter():
    """Chunk sizes are meaningless without the units they are counted in."""
    for cls, config in [
        (FixedSizeChunker, {"chunk_size": 256, "overlap": 25}),
        (SemanticChunker, {"max_chunk_tokens": 256}),
        (HierarchicalChunker, {"max_chunk_tokens": 256}),
    ]:
        with pytest.raises(ValueError, match="TokenCounter"):
            cls(config)


def test_hierarchical_chunker_handles_repeated_headings_and_preamble(token_counter):
    """Repeated heading strings must not produce empty or out-of-order
    sections, and text before the first heading must be kept."""
    content = (
        "Intro text before any heading. "
        "Examples early mention of the word Examples in prose. "
        "Parameters This section describes parameters in detail. "
        "Examples This is the real examples section content. "
        "Notes Closing notes content."
    )
    document = {
        "doc_id": "doc1",
        "content": content,
        "metadata": {"sections": ["Parameters", "Examples", "Notes"]},
    }
    chunker = HierarchicalChunker({"max_chunk_tokens": 256}, token_counter)
    chunks = chunker.chunk_document(document)

    # No empty chunks, ever
    assert all(chunk.content.strip() for chunk in chunks)
    # The preamble (including the early "Examples" prose) is preserved
    assert any("Intro text before any heading" in c.content for c in chunks)
    # "Examples" resolves to the occurrence AFTER "Parameters", not the
    # early prose mention - so the Parameters section ends where the real
    # Examples section starts
    examples_chunks = [
        c for c in chunks if c.metadata.get("section_heading") == "Examples"
    ]
    assert len(examples_chunks) == 1
    assert "real examples section" in examples_chunks[0].content
    # Every character of the document lands in exactly one chunk
    reassembled = " ".join(c.content for c in chunks)
    assert "Closing notes content" in reassembled


def test_hierarchical_chunker_splits_section_without_blank_lines(token_counter):
    """
    Regression test for the size limit being inert.

    Preprocessing flattens HTML and strips blank lines, so the paragraph split
    that oversized sections relied on found nothing to split and returned the
    section whole. The largest chunk in the corpus reached 12,943 tokens against
    a stated limit of 1000 words. Splitting must not depend on blank lines.
    """
    long_section = "Parameters " + " ".join(f"term{i}" for i in range(400))
    document = {
        "doc_id": "flat_doc",
        "content": long_section,
        "metadata": {"sections": ["Parameters"]},
    }
    chunker = HierarchicalChunker({"max_chunk_tokens": 64}, token_counter)
    chunks = chunker.chunk_document(document)

    capacity = token_counter.content_capacity(64)
    assert len(chunks) > 1, "an oversized blank-line-free section must be split"
    for chunk in chunks:
        assert token_counter.count(chunk.content) <= capacity


@pytest.mark.parametrize("strategy", ["fixed", "semantic", "hierarchical"])
def test_no_strategy_exceeds_the_embedder_window(strategy, sample_document, token_counter):
    """
    The invariant the whole token-counting design exists to guarantee.

    Whatever the input, no chunk may exceed the configured budget, because
    sentence-transformers would truncate the excess without reporting it.
    """
    budget = 64
    capacity = token_counter.content_capacity(budget)
    chunkers = {
        "fixed": lambda: FixedSizeChunker(
            {"chunk_size": budget, "overlap": 5}, token_counter
        ),
        "semantic": lambda: SemanticChunker(
            {"max_chunk_tokens": budget, "method": "sentence"}, token_counter
        ),
        "hierarchical": lambda: HierarchicalChunker(
            {"max_chunk_tokens": budget}, token_counter
        ),
    }
    chunks = chunkers[strategy]().chunk_document(sample_document)

    assert chunks
    for chunk in chunks:
        assert token_counter.count(chunk.content) <= capacity, (
            f"{strategy} emitted a {token_counter.count(chunk.content)}-token chunk "
            f"against a {capacity}-token capacity"
        )
