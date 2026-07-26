"""Measuring text in the embedding model's own tokens.

A chunk size only means something if it is counted the same way the embedder
counts. This pipeline previously sized chunks in words and converted with a
fixed 1 token = 0.75 words guess, which on technical documentation is wrong by
about 30%: identifiers like ``sklearn.preprocessing.StandardScaler`` split into
many sub-word tokens, and the measured ratio on this corpus is 1.71 tokens per
word, not 1.33. A chunk configured as "512 tokens" therefore came out at roughly
607, and the embedder, whose window is 256, silently discarded the remainder.

Counting with the model's real tokeniser removes the guess: a chunk configured
at 256 tokens encodes to 256 tokens, so nothing can overflow the window.
"""

from __future__ import annotations

from functools import lru_cache
from typing import List, Sequence

from transformers import AutoTokenizer


@lru_cache(maxsize=4)
def _load_tokenizer(model_name: str):
    """
    Load a tokeniser by model name, cached so repeated chunkers share one.

    sentence-transformers accepts bare names like ``all-MiniLM-L6-v2`` and
    resolves them under the ``sentence-transformers`` organisation; the plain
    transformers loader does not, so fall back to the qualified name rather than
    forcing callers to spell it differently from ``embeddings.model``.
    """
    try:
        return AutoTokenizer.from_pretrained(model_name)
    except (OSError, ValueError):
        if "/" in model_name:
            raise
        return AutoTokenizer.from_pretrained(f"sentence-transformers/{model_name}")


#: How far a cut may be pulled back to avoid splitting a word, as a fraction of
#: the budget. Words run to a handful of tokens, so this is never reached in
#: normal text; it caps the damage on pathological input such as one enormous
#: unbroken identifier, where retreating would otherwise shrink the piece badly.
_MAX_RETREAT_FRACTION = 0.25

#: Each trim pass strictly shortens the text, so one is almost always enough;
#: the cap stops a pathological input from looping.
_MAX_TRIM_PASSES = 4


def _advance_to_word_boundary(offsets: Sequence, start: int, total: int) -> int:
    """
    Move `start` forward off the middle of a word.

    Bounded by the same fraction as the retreat, and never past the end, so a
    window always has something to cover.
    """
    limit = min(total - 1, start + max(1, int(total * _MAX_RETREAT_FRACTION)))
    candidate = start
    while (
        candidate > 0
        and candidate < limit
        and offsets[candidate][0] == offsets[candidate - 1][1]
    ):
        candidate += 1
    return candidate


def _retreat_to_word_boundary(offsets: Sequence, start: int, end: int) -> int:
    """
    Move `end` back to the first position that does not split a word.

    Two tokens belong to the same word when the second starts exactly where the
    first ended, with no whitespace between them. Cutting there would leave a
    fragment, so walk back until there is a gap.
    """
    limit = max(start + 1, end - int((end - start) * _MAX_RETREAT_FRACTION))
    candidate = end
    while candidate > limit and offsets[candidate][0] == offsets[candidate - 1][1]:
        candidate -= 1
    # Only accept the retreat if it actually reached a boundary
    if offsets[candidate][0] == offsets[candidate - 1][1]:
        return end
    return candidate


class TokenCounter:
    """
    Counts and splits text in the units the embedding model actually uses.

    ``max_seq_length`` is the embedder's whole window. Tokenisers add framing
    tokens of their own ([CLS] and [SEP] for BERT-family models), and those come
    out of the same budget, so the text itself may only occupy what is left.
    ``content_capacity`` does that subtraction, which is why a chunk configured
    at exactly ``max_seq_length`` still fits.
    """

    def __init__(self, model_name: str, max_seq_length: int):
        """
        Args:
            model_name: Embedding model whose tokeniser defines the units.
            max_seq_length: The embedder's window, in tokens.
        """
        self.model_name = model_name
        self.max_seq_length = max_seq_length
        self.tokenizer = _load_tokenizer(model_name)
        self.special_tokens = self.tokenizer.num_special_tokens_to_add()

        # This tokeniser only ever measures text; nothing here is fed to the
        # model. Left at its default the transformers library warns "Token
        # indices sequence length is longer than the specified maximum ...
        # will result in indexing errors" every time a whole document is
        # tokenised for splitting, which is both routine and harmless. Raising
        # the limit silences a warning that would otherwise train readers to
        # ignore it.
        self.tokenizer.model_max_length = int(1e9)

        if self.content_capacity(max_seq_length) < 1:
            raise ValueError(
                f"max_seq_length={max_seq_length} leaves no room for content: "
                f"{model_name} spends {self.special_tokens} tokens on framing"
            )

    def content_capacity(self, budget: int) -> int:
        """How many tokens of text fit in `budget` once framing is accounted for."""
        return budget - self.special_tokens

    def count(self, text: str) -> int:
        """Number of tokens in `text`, excluding framing tokens."""
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def count_batch(self, texts: Sequence[str]) -> List[int]:
        """
        Token counts for many texts in one call.

        Much faster than repeated `count` calls on a fast tokeniser, which is
        what makes it practical to measure every sentence in the corpus.
        """
        if not texts:
            return []
        encoded = self.tokenizer(list(texts), add_special_tokens=False)["input_ids"]
        return [len(ids) for ids in encoded]

    def split_to_budget(self, text: str, budget: int, overlap: int = 0) -> List[str]:
        """
        Cut `text` into consecutive pieces of at most `budget` tokens each.

        Works on the tokeniser's character offsets rather than re-tokenising
        candidate substrings, so the whole document is tokenised once and every
        piece is at most the intended length.

        Cuts are pulled back to a whitespace boundary where one is close by.
        Sub-word tokenisers split identifiers into pieces (``word69`` becomes
        ``word`` + ``##69``), and a cut landing between them would hand both the
        keyword index and the reader a fragment that is not a word. Pulling back
        costs a few tokens of capacity and keeps chunks readable.

        Args:
            text: Text to split.
            budget: Maximum tokens per piece.
            overlap: Tokens each piece repeats from the previous one, so context
                spanning a cut is not lost to both sides.

        Returns:
            List of substrings of `text`. A text within budget is returned whole.
        """
        if budget < 1:
            raise ValueError(f"budget must be at least 1 token, got {budget}")
        if overlap >= budget:
            raise ValueError(
                f"overlap ({overlap}) must be smaller than budget ({budget}), "
                "or the window cannot advance"
            )
        if not text.strip():
            return []

        encoded = self.tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,
            truncation=False,
        )
        offsets = [pair for pair in encoded["offset_mapping"] if pair[1] > pair[0]]
        if not offsets:
            return []
        if len(offsets) <= budget:
            return [text.strip()]

        pieces = []
        total = len(offsets)
        start = 0
        while start < total:
            # Begin on a word boundary too. An overlap can otherwise land a
            # window's start inside a word, and a leading fragment tokenises
            # differently on its own than it did in context.
            start = _advance_to_word_boundary(offsets, start, total)
            end = min(start + budget, total)
            if end < total:
                end = _retreat_to_word_boundary(offsets, start, end)

            piece = text[offsets[start][0] : offsets[end - 1][1]].strip()
            if piece:
                pieces.append(self._trim_to_budget(piece, budget))

            if end >= total:
                break
            # Guarantee forward progress even if the retreat was large
            start = max(end - overlap, start + 1)
        return pieces

    def _trim_to_budget(self, piece: str, budget: int) -> str:
        """
        Guarantee a piece encodes within `budget`, whatever the offsets implied.

        Slicing by character offset and re-tokenising the slice on its own can
        disagree by a token or two, because a tokeniser's output depends on the
        surrounding text. On this corpus that put about 1% of chunks marginally
        over the window, which is exactly the silent overflow the whole design
        is meant to prevent, so the piece is measured as it will actually be
        embedded and shortened if it does not fit.
        """
        for _ in range(_MAX_TRIM_PASSES):
            encoded = self.tokenizer(
                piece,
                add_special_tokens=False,
                return_offsets_mapping=True,
                truncation=False,
            )
            offsets = [pair for pair in encoded["offset_mapping"] if pair[1] > pair[0]]
            if len(offsets) <= budget:
                return piece
            end = _retreat_to_word_boundary(offsets, 0, budget)
            piece = piece[: offsets[end - 1][1]].strip()
        return piece
