"""Semantic chunking based on natural language boundaries."""

from __future__ import annotations
import re
from typing import Dict, List, Any

from .base_chunker import BaseChunker, Chunk
from .token_counter import TokenCounter


class SemanticChunker(BaseChunker):
    """
    Chunks documents based on semantic boundaries (sentences/paragraphs).

    Attempts to keep semantically related content together by splitting
    on natural boundaries and building chunks that don't exceed a maximum size.
    A single unit longer than the budget is split on token boundaries so no
    emitted chunk ever exceeds the limit.

    Sizes are in the embedding model's tokens. An earlier version counted words,
    which meant a 1000-word limit produced chunks of roughly 1700 tokens against
    an embedder window of 256, so most of each chunk was discarded unread.

    Known limitation: sentence splitting is regex-based (punctuation followed
    by whitespace and a capital letter), so abbreviations like "e.g. The" or
    "Fig. 3" can produce false sentence boundaries. Acceptable here because
    chunks are built from *groups* of sentences, so an occasional bad split
    only moves a boundary by a few words; a proper tokenizer (spaCy/nltk)
    would be the upgrade path if unit fidelity started to matter.
    """

    def __init__(self, config: Dict[str, Any] = None, token_counter: TokenCounter = None):
        """
        Initialize semantic chunker.

        Args:
            config: Configuration with 'max_chunk_tokens' and 'method'
            token_counter: Counter defining the token units
        """
        super().__init__(config, token_counter)
        self.max_chunk_tokens = self.config.get("max_chunk_tokens", 256)
        self.method = self.config.get("method", "sentence")  # "sentence" or "paragraph"

        # As in the fixed chunker, the configured size is the embedder's whole
        # window and the text gets what the framing tokens leave.
        self.content_size = self.token_counter.content_capacity(self.max_chunk_tokens)
        if self.content_size < 1:
            raise ValueError(
                f"max_chunk_tokens={self.max_chunk_tokens} leaves no room for text "
                f"once the tokeniser's {self.token_counter.special_tokens} framing "
                "tokens are accounted for"
            )

    def get_strategy_name(self) -> str:
        """Get strategy name."""
        return "semantic"
    
    def chunk_document(self, document: Dict[str, Any]) -> List[Chunk]:
        """
        Chunk document based on semantic boundaries.
        
        Args:
            document: Document dictionary with 'content', 'doc_id', etc.
            
        Returns:
            List of Chunk objects
        """
        content = document.get("content", "")
        doc_id = document.get("doc_id", "unknown")
        
        if not content or not content.strip():
            return []
        
        # Split into semantic units (sentences or paragraphs)
        if self.method == "paragraph":
            units = self._split_paragraphs(content)
        else:  # Default to sentence
            units = self._split_sentences(content)
        
        if not units:
            return []

        # One batched call rather than one per unit: on a fast tokeniser this is
        # the difference between measuring the corpus in seconds and in minutes.
        raw_counts = self.token_counter.count_batch(units)

        # A single unit longer than the limit (e.g. a huge paragraph, or a
        # wall of text the sentence regex could not split) would otherwise
        # become an oversized chunk; split such units on token boundaries. Only
        # the rare oversized unit takes this path, measured above.
        if any(n > self.content_size for n in raw_counts):
            units = [
                piece
                for unit, n in zip(units, raw_counts)
                for piece in (
                    [unit] if n <= self.content_size else self._split_oversized_unit(unit)
                )
            ]
            raw_counts = self.token_counter.count_batch(units)

        if not units:
            return []
        unit_tokens = raw_counts

        # Group units into chunks that don't exceed the budget
        chunks = []
        current_chunk_units = []
        current_token_count = 0
        chunk_index = 0

        for unit, tokens in zip(units, unit_tokens):
            # If adding this unit would exceed the budget and we have content, finalize chunk
            if current_token_count + tokens > self.content_size and current_chunk_units:
                chunk_text = " ".join(current_chunk_units)
                chunks.append(self._create_chunk_object(
                    chunk_text, doc_id, chunk_index, document, len(current_chunk_units)
                ))

                current_chunk_units = []
                current_token_count = 0
                chunk_index += 1

            # Add unit to current chunk
            current_chunk_units.append(unit)
            current_token_count += tokens

        # Add final chunk if there's remaining content
        if current_chunk_units:
            chunk_text = " ".join(current_chunk_units)
            chunks.append(self._create_chunk_object(
                chunk_text, doc_id, chunk_index, document, len(current_chunk_units)
            ))

        return chunks
    
    def _create_chunk_object(
        self,
        chunk_text: str,
        doc_id: str,
        chunk_index: int,
        document: Dict[str, Any],
        unit_count: int
    ) -> Chunk:
        """Create a Chunk object with metadata."""
        base_metadata = self._extract_metadata(document)
        base_metadata.update({
            "max_chunk_tokens": self.max_chunk_tokens,
            "method": self.method,
            "token_count": self.token_counter.count(chunk_text),
            "word_count": len(chunk_text.split()),
            "char_count": len(chunk_text),
            "unit_count": unit_count,  # number of sentences/paragraphs
        })
        
        return Chunk(
            content=chunk_text,
            chunk_id=self._create_chunk_id(doc_id, chunk_index),
            doc_id=doc_id,
            chunk_index=chunk_index,
            metadata=base_metadata,
        )
    
    def _split_oversized_unit(self, unit: str) -> List[str]:
        """
        Split a unit exceeding the token budget into budget-sized pieces.

        Units at or under the limit pass through unchanged (the common case),
        so the tokeniser is only asked to work on the rare oversized one.

        Args:
            unit: A single sentence or paragraph

        Returns:
            List of pieces, each at most content_size tokens
        """
        return self.token_counter.split_to_budget(unit, budget=self.content_size)

    def _split_sentences(self, text: str) -> List[str]:
        """
        Split text into sentences.
        
        Uses a simple regex-based approach. For better sentence splitting,
        could integrate spaCy or nltk, but this works well for most cases.
        
        Args:
            text: Input text
            
        Returns:
            List of sentences
        """
        # Simple sentence boundary detection
        # Handles: . ! ? followed by space and capital letter or end of string
        sentence_pattern = r'(?<=[.!?])\s+(?=[A-Z])|(?<=[.!?])$'
        sentences = re.split(sentence_pattern, text)
        
        # Clean up and filter empty sentences
        sentences = [s.strip() for s in sentences if s.strip()]
        
        return sentences
    
    def _split_paragraphs(self, text: str) -> List[str]:
        """
        Split text into paragraphs.
        
        Args:
            text: Input text
            
        Returns:
            List of paragraphs
        """
        # Split on double newlines or multiple newlines
        paragraphs = re.split(r'\n\s*\n', text)
        
        # Clean up and filter empty paragraphs
        paragraphs = [p.strip() for p in paragraphs if p.strip()]
        
        return paragraphs

