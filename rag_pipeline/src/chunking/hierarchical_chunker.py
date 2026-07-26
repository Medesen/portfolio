"""Hierarchical chunking based on document structure."""

from __future__ import annotations
import re
from typing import Dict, List, Any, Optional, Tuple

from .base_chunker import BaseChunker, Chunk
from .token_counter import TokenCounter


class HierarchicalChunker(BaseChunker):
    """
    Chunks documents based on their hierarchical structure (sections, subsections).

    Uses the section headings extracted during preprocessing to create chunks
    that respect document structure, making them more semantically coherent.

    Sizes are in the embedding model's tokens. Note that the size limit here is
    a genuine limit, not advice: an earlier version split oversized sections on
    blank lines, which the HTML parser strips during preprocessing, so sections
    with no blank lines left were emitted whole however large they were. The
    largest chunk in the corpus reached 12,943 tokens against a stated limit of
    1000 words. Splitting now falls back to token boundaries when paragraph
    boundaries are unavailable, so the limit always holds.
    """

    def __init__(self, config: Dict[str, Any] = None, token_counter: TokenCounter = None):
        """
        Initialize hierarchical chunker.

        Args:
            config: Configuration with 'max_chunk_tokens'
            token_counter: Counter defining the token units
        """
        super().__init__(config, token_counter)
        self.max_chunk_tokens = self.config.get("max_chunk_tokens", 256)

        self.content_size = self.token_counter.content_capacity(self.max_chunk_tokens)
        if self.content_size < 1:
            raise ValueError(
                f"max_chunk_tokens={self.max_chunk_tokens} leaves no room for text "
                f"once the tokeniser's {self.token_counter.special_tokens} framing "
                "tokens are accounted for"
            )

    def get_strategy_name(self) -> str:
        """Get strategy name."""
        return "hierarchical"
    
    def chunk_document(self, document: Dict[str, Any]) -> List[Chunk]:
        """
        Chunk document based on hierarchical structure.
        
        Args:
            document: Document dictionary with 'content', 'doc_id', 'metadata.sections', etc.
            
        Returns:
            List of Chunk objects
        """
        content = document.get("content", "")
        doc_id = document.get("doc_id", "unknown")
        sections = document.get("metadata", {}).get("sections", [])
        
        if not content or not content.strip():
            return []
        
        # If no sections found, fall back to paragraph-based chunking
        if not sections:
            return self._chunk_by_paragraphs(content, doc_id, document)
        
        # Split content by section headings
        section_chunks = self._split_by_sections(content, sections)
        
        # Build chunks, splitting large sections if needed
        chunks = []
        chunk_index = 0
        
        for section_heading, section_content in section_chunks:
            # If section is small enough, keep it as one chunk
            token_count = self.token_counter.count(section_content)

            if token_count <= self.content_size:
                chunk = self._create_chunk_object(
                    section_content,
                    doc_id,
                    chunk_index,
                    document,
                    section_heading
                )
                chunks.append(chunk)
                chunk_index += 1
            else:
                # Section too large, split it further
                sub_chunks = self._split_large_section(
                    section_content, doc_id, chunk_index, document, section_heading
                )
                chunks.extend(sub_chunks)
                chunk_index += len(sub_chunks)
        
        return chunks
    
    def _split_by_sections(
        self, content: str, sections: List[str]
    ) -> List[Tuple[Optional[str], str]]:
        """
        Split content by section headings, scanning left to right.

        Each heading is located strictly AFTER the position where the previous
        heading matched. Technical docs repeat heading strings constantly
        ("Examples", "Notes", "Parameters"), so matching every heading at its
        first occurrence — as an earlier implementation did — could place a
        section's end before its start, yielding empty chunks. Headings that
        cannot be found in the flattened text are skipped, and any text before
        the first matched heading is kept as a heading-less preamble section
        rather than silently dropped.

        Args:
            content: Full document content
            sections: List of section headings, in document order

        Returns:
            List of (section_heading, section_content) tuples; the heading is
            None for the preamble.
        """
        # Locate each heading sequentially so boundaries are monotone.
        positions: List[Tuple[str, int]] = []
        search_from = 0
        for section in sections:
            idx = content.find(section, search_from)
            if idx == -1:
                continue
            positions.append((section, idx))
            search_from = idx + len(section)

        if not positions:
            # Headings exist in metadata but none survive in the flattened
            # text: treat the whole document as one heading-less section.
            return [(None, content)] if content.strip() else []

        result: List[Tuple[Optional[str], str]] = []
        preamble = content[: positions[0][1]].strip()
        if preamble:
            result.append((None, preamble))

        for i, (section, start_pos) in enumerate(positions):
            end_pos = positions[i + 1][1] if i + 1 < len(positions) else len(content)
            section_content = content[start_pos:end_pos].strip()
            if section_content:
                result.append((section, section_content))

        return result
    
    def _split_large_section(
        self,
        section_content: str,
        doc_id: str,
        start_index: int,
        document: Dict[str, Any],
        section_heading: str
    ) -> List[Chunk]:
        """
        Split a large section into smaller chunks.

        Args:
            section_content: Content of the section
            doc_id: Document ID
            start_index: Starting chunk index
            document: Original document
            section_heading: The section heading

        Returns:
            List of chunks
        """
        return self._pack_paragraphs(
            section_content, doc_id, start_index, document, section_heading
        )

    def _chunk_by_paragraphs(
        self, content: str, doc_id: str, document: Dict[str, Any]
    ) -> List[Chunk]:
        """
        Fallback to paragraph-based chunking when no sections available.

        Args:
            content: Document content
            doc_id: Document ID
            document: Original document

        Returns:
            List of chunks
        """
        return self._pack_paragraphs(content, doc_id, 0, document, None)

    def _pack_paragraphs(
        self,
        text: str,
        doc_id: str,
        start_index: int,
        document: Dict[str, Any],
        section_heading: Optional[str],
    ) -> List[Chunk]:
        """
        Group paragraphs into chunks that stay within the token budget.

        Paragraph boundaries are preferred because they preserve readable units,
        but they are not always available: preprocessing flattens the HTML and
        strips blank lines, so a section can arrive as one unbroken block. Any
        paragraph that alone exceeds the budget is therefore cut on token
        boundaries, which is what makes the limit unconditional.

        Args:
            text: Text to divide
            doc_id: Document ID
            start_index: Chunk index to start numbering from
            document: Original document
            section_heading: Heading to record on each chunk, or None

        Returns:
            List of chunks, none exceeding the budget
        """
        paragraphs = re.split(r'\n\s*\n', text)
        paragraphs = [p.strip() for p in paragraphs if p.strip()]
        if not paragraphs:
            return []

        counts = self.token_counter.count_batch(paragraphs)
        if any(n > self.content_size for n in counts):
            paragraphs = [
                piece
                for para, n in zip(paragraphs, counts)
                for piece in (
                    [para]
                    if n <= self.content_size
                    else self.token_counter.split_to_budget(para, budget=self.content_size)
                )
            ]
            counts = self.token_counter.count_batch(paragraphs)

        chunks = []
        current_paragraphs: List[str] = []
        current_token_count = 0
        chunk_index = start_index

        for para, tokens in zip(paragraphs, counts):
            # If adding this would exceed the budget, finalize current chunk
            if current_token_count + tokens > self.content_size and current_paragraphs:
                chunks.append(self._create_chunk_object(
                    "\n\n".join(current_paragraphs), doc_id, chunk_index,
                    document, section_heading
                ))
                current_paragraphs = []
                current_token_count = 0
                chunk_index += 1

            current_paragraphs.append(para)
            current_token_count += tokens

        # Add final chunk
        if current_paragraphs:
            chunks.append(self._create_chunk_object(
                "\n\n".join(current_paragraphs), doc_id, chunk_index,
                document, section_heading
            ))

        return chunks


    def _create_chunk_object(
        self,
        chunk_text: str,
        doc_id: str,
        chunk_index: int,
        document: Dict[str, Any],
        section_heading: str = None
    ) -> Chunk:
        """Create a Chunk object with metadata."""
        base_metadata = self._extract_metadata(document)
        base_metadata.update({
            "max_chunk_tokens": self.max_chunk_tokens,
            "token_count": self.token_counter.count(chunk_text),
            "word_count": len(chunk_text.split()),
            "char_count": len(chunk_text),
            "section_heading": section_heading,
        })
        
        return Chunk(
            content=chunk_text,
            chunk_id=self._create_chunk_id(doc_id, chunk_index),
            doc_id=doc_id,
            chunk_index=chunk_index,
            metadata=base_metadata,
        )

