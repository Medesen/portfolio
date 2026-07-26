"""Fixed-size chunking with overlap."""

from __future__ import annotations
from typing import Dict, List, Any

from .base_chunker import BaseChunker, Chunk
from .token_counter import TokenCounter


class FixedSizeChunker(BaseChunker):
    """
    Chunks documents into fixed-size pieces with overlap.

    Sizes are in the embedding model's tokens, counted with that model's own
    tokeniser, so a chunk configured at 256 tokens encodes to 256 tokens. An
    earlier version approximated tokens as words at a fixed 1:0.75 ratio, which
    on this corpus understated the true count by about 30% and produced chunks
    the embedder could not read in full.
    """

    def __init__(self, config: Dict[str, Any] = None, token_counter: TokenCounter = None):
        """
        Initialize fixed-size chunker.

        Args:
            config: Configuration with 'chunk_size' and 'overlap' (in tokens)
            token_counter: Counter defining the token units
        """
        super().__init__(config, token_counter)
        self.chunk_size = self.config.get("chunk_size", 256)
        self.overlap = self.config.get("overlap", 25)

        # The configured size is the embedder's whole window, framing tokens
        # included, so the text itself gets what is left over.
        self.content_size = self.token_counter.content_capacity(self.chunk_size)

        if self.content_size < 1:
            raise ValueError(
                f"chunk_size={self.chunk_size} tokens leaves no room for text once "
                f"the tokeniser's {self.token_counter.special_tokens} framing tokens "
                "are accounted for"
            )
        if self.overlap < 0:
            raise ValueError(f"overlap must be >= 0 tokens, got {self.overlap}")
        # The window advances by (content_size - overlap) each step; if that is
        # not positive the split never terminates.
        if self.overlap >= self.content_size:
            raise ValueError(
                f"overlap ({self.overlap} tokens) must be smaller than the usable "
                f"chunk size ({self.content_size} tokens), or the chunk window "
                "cannot advance"
            )

    def get_strategy_name(self) -> str:
        """Get strategy name."""
        return "fixed"

    def chunk_document(self, document: Dict[str, Any]) -> List[Chunk]:
        """
        Chunk document into fixed-size pieces with overlap.

        Args:
            document: Document dictionary with 'content', 'doc_id', etc.

        Returns:
            List of Chunk objects
        """
        content = document.get("content", "")
        doc_id = document.get("doc_id", "unknown")

        if not content or not content.strip():
            return []

        # One pass over the document's token offsets produces every window, so
        # each piece is exactly the intended length rather than an estimate.
        pieces = self.token_counter.split_to_budget(
            content, budget=self.content_size, overlap=self.overlap
        )

        chunks = []
        for chunk_index, piece in enumerate(pieces):
            base_metadata = self._extract_metadata(document)
            base_metadata.update({
                "chunk_size": self.chunk_size,
                "overlap": self.overlap,
                "token_count": self.token_counter.count(piece),
                "word_count": len(piece.split()),
                "char_count": len(piece),
            })

            chunks.append(Chunk(
                content=piece,
                chunk_id=self._create_chunk_id(doc_id, chunk_index),
                doc_id=doc_id,
                chunk_index=chunk_index,
                metadata=base_metadata,
            ))

        return chunks
