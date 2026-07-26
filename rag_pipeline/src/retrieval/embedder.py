"""Embedding generation using sentence-transformers."""

from __future__ import annotations
from typing import List, Optional, Union, Dict, Any
import numpy as np
from sentence_transformers import SentenceTransformer

from ..utils.logger import get_logger


def _architectural_ceiling(model: SentenceTransformer) -> Optional[int]:
    """
    Longest sequence the underlying transformer can physically accept.

    This is the size of the model's positional embedding table: feed it more
    tokens than that and there is no position vector to add, so it cannot run.
    It is a hard architectural limit, distinct from the (usually lower) default
    that sentence-transformers configures.

    Returns None if the model does not expose the attribute, in which case the
    caller skips the bounds check rather than guessing.
    """
    try:
        return int(model[0].auto_model.config.max_position_embeddings)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        return None


class Embedder:
    """
    Wrapper for embedding generation using sentence-transformers.

    Designed to be modular - changing the embedding model only requires
    updating the model_name parameter or swapping the underlying library.
    """

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        device: str = "cpu",
        batch_size: int = 32,
        max_seq_length: Optional[int] = None,
        logger_name: str = "embedder"
    ):
        """
        Initialize embedder.

        Args:
            model_name: Name of the sentence-transformer model
            device: Device to run on ('cpu' or 'cuda')
            batch_size: Batch size for encoding
            max_seq_length: Maximum tokens per text. Anything past this is
                discarded before embedding. None keeps the model's own default,
                which for all-MiniLM-L6-v2 is 256 - half the 512 the architecture
                allows. Set explicitly so the limit is visible in config rather
                than inherited silently.
            logger_name: Logger name
        """
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.logger = get_logger(logger_name)

        self.logger.info(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name, device=device)
        self.embedding_dim = self.model.get_sentence_embedding_dimension()

        # Truncation is silent: sentence-transformers drops the overflow without
        # warning, so an oversized chunk is embedded from its opening tokens
        # alone and nothing downstream can tell. Making the limit explicit is
        # what turns it from an invisible default into a stated choice.
        default_seq_length = self.model.max_seq_length
        if max_seq_length is not None:
            ceiling = _architectural_ceiling(self.model)
            if ceiling is not None and max_seq_length > ceiling:
                raise ValueError(
                    f"max_seq_length={max_seq_length} exceeds what {model_name} can "
                    f"accept ({ceiling} tokens, the size of its positional embedding "
                    f"table). Lower it, or switch to a longer-context model."
                )
            self.model.max_seq_length = max_seq_length
        self.max_seq_length = self.model.max_seq_length

        self.logger.info(
            f"Model loaded. Embedding dimension: {self.embedding_dim}, "
            f"Device: {device}, Max sequence length: {self.max_seq_length} tokens"
            + (
                f" (model default was {default_seq_length})"
                if self.max_seq_length != default_seq_length
                else ""
            )
        )

    def embed(
        self,
        texts: Union[str, List[str]],
        show_progress: bool = False,
        normalize: bool = True
    ) -> Union[np.ndarray, List[np.ndarray]]:
        """
        Generate embeddings for text(s).
        
        Args:
            texts: Single text string or list of texts
            show_progress: Whether to show progress bar
            normalize: Whether to normalize embeddings to unit length
            
        Returns:
            Embedding array(s). If input is single string, returns single array.
            If input is list, returns list of arrays.
        """
        single_input = isinstance(texts, str)
        if single_input:
            texts = [texts]
        
        # Generate embeddings
        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=normalize,
            convert_to_numpy=True
        )
        
        # Return single array for single input, list for multiple
        if single_input:
            return embeddings[0]
        return embeddings
    
    def embed_chunks(
        self,
        chunks: List[Any],  # List of Chunk objects
        show_progress: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Embed a list of Chunk objects and return them with embeddings.
        
        Args:
            chunks: List of Chunk objects (from chunking module)
            show_progress: Whether to show progress bar
            
        Returns:
            List of dictionaries with chunk data + embeddings
        """
        # Extract text content from chunks
        texts = [chunk.content for chunk in chunks]
        
        self.logger.info(f"Generating embeddings for {len(texts)} chunks...")
        
        # Generate embeddings
        embeddings = self.embed(texts, show_progress=show_progress)
        
        # Combine chunks with embeddings
        result = []
        for chunk, embedding in zip(chunks, embeddings):
            chunk_dict = chunk.to_dict()
            chunk_dict["embedding"] = embedding.tolist()  # Convert to list for JSON serialization
            result.append(chunk_dict)
        
        self.logger.info(f"Generated {len(result)} embeddings")
        return result
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the current model.
        
        Returns:
            Dictionary with model information
        """
        return {
            "model_name": self.model_name,
            "embedding_dim": self.embedding_dim,
            "device": self.device,
            "batch_size": self.batch_size,
            "max_seq_length": self.max_seq_length,
        }
    
    @staticmethod
    def get_available_models() -> List[str]:
        """
        Get list of recommended embedding models.
        
        Returns:
            List of model names
        """
        return [
            "all-MiniLM-L6-v2",  # Fast, good quality, 384 dims
            "all-mpnet-base-v2",  # Better quality, slower, 768 dims
            "multi-qa-MiniLM-L6-cos-v1",  # Optimized for Q&A
            "paraphrase-MiniLM-L6-v2",  # Good for paraphrase detection
        ]

