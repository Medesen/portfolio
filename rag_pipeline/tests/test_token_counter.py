"""
Test token counting against the embedding model's own tokeniser.

Chunk sizes are only meaningful in the units the embedder uses, so these tests
pin the behaviour the chunkers rely on: counts match the model, splits never
exceed the budget, and no text is lost at a cut.
"""

import pytest

from src.chunking import TokenCounter


def test_counts_match_the_model_tokenizer(token_counter):
    """count() must agree with the tokeniser the embedder actually runs."""
    text = "StandardScaler removes the mean and scales to unit variance."
    expected = len(token_counter.tokenizer.encode(text, add_special_tokens=False))
    assert token_counter.count(text) == expected


def test_batch_counting_matches_individual_counting(token_counter):
    """The batched path is an optimisation, not a different measurement."""
    texts = ["PCA reduces dimensionality.", "Pipeline chains transformers.", "x"]
    assert token_counter.count_batch(texts) == [token_counter.count(t) for t in texts]


def test_batch_counting_handles_empty_input(token_counter):
    assert token_counter.count_batch([]) == []


def test_content_capacity_reserves_framing_tokens(token_counter):
    """
    The tokeniser wraps text in [CLS]/[SEP], and those come out of the same
    window, so text may only fill what is left.
    """
    assert token_counter.content_capacity(256) == 256 - token_counter.special_tokens
    assert token_counter.special_tokens > 0


def test_encoded_chunk_fits_the_window(token_counter):
    """
    The invariant that matters: text filled to content_capacity still encodes
    within max_seq_length once framing is added.
    """
    words = []
    capacity = token_counter.content_capacity(256)
    while token_counter.count(" ".join(words + ["word"])) <= capacity:
        words.append("word")

    encoded = token_counter.tokenizer.encode(" ".join(words), add_special_tokens=True)
    assert len(encoded) <= token_counter.max_seq_length


def test_short_text_is_returned_whole(token_counter):
    text = "A short sentence about PCA."
    assert token_counter.split_to_budget(text, budget=64) == [text]


def test_empty_text_yields_no_pieces(token_counter):
    assert token_counter.split_to_budget("   ", budget=64) == []


def test_split_respects_the_budget(token_counter):
    """No piece may exceed the budget, which is the whole point of splitting."""
    text = " ".join(f"term{i}" for i in range(500))
    pieces = token_counter.split_to_budget(text, budget=32)

    assert len(pieces) > 1
    for piece in pieces:
        assert token_counter.count(piece) <= 32


def test_split_preserves_all_words_in_order(token_counter):
    """
    Cuts must not fall inside a word. Sub-word tokenisers break `term69` into
    `term` + `##69`, and an unguarded cut between them would emit a fragment
    that is not a word in either piece.
    """
    words = [f"term{i}" for i in range(500)]
    text = " ".join(words)
    pieces = token_counter.split_to_budget(text, budget=32)

    assert " ".join(pieces).split() == words


def test_overlap_repeats_content_between_pieces(token_counter):
    text = " ".join(f"term{i}" for i in range(200))
    pieces = token_counter.split_to_budget(text, budget=32, overlap=8)

    assert len(pieces) > 1
    first_tail = pieces[0].split()[-1]
    assert first_tail in pieces[1].split()


def test_overlap_must_be_smaller_than_budget(token_counter):
    """Otherwise the window cannot advance and splitting never terminates."""
    with pytest.raises(ValueError, match="overlap"):
        token_counter.split_to_budget("some text", budget=16, overlap=16)


def test_rejects_a_window_with_no_room_for_content():
    """A window smaller than the framing tokens cannot hold any text."""
    with pytest.raises(ValueError, match="no room for content"):
        TokenCounter("all-MiniLM-L6-v2", max_seq_length=1)
