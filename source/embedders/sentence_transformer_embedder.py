"""
Sentence-transformer based embedding generator.
Downloads the model on first run; subsequent runs use the local cache.
"""
import logging
from typing import Any, Dict, List

from sentence_transformers import SentenceTransformer
from tqdm import tqdm

logger = logging.getLogger(__name__)


class SentenceTransformerEmbedder:
    """Generates semantic embeddings for academic paper abstracts."""

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the embedder.

        Args:
            config: Full application configuration
        """
        embedding_cfg = config.get('embedding', {})
        self.model_name: str = embedding_cfg.get('model', 'all-MiniLM-L6-v2')
        self.batch_size: int = int(embedding_cfg.get('batch_size', 64))
        self._model: SentenceTransformer | None = None

    def get_model(self) -> SentenceTransformer:
        """Lazy-load the model (cached after first call)."""
        if self._model is None:
            logger.info("Loading embedding model: %s", self.model_name)
            self._model = SentenceTransformer(self.model_name)
            logger.info(
                "Model loaded (embedding dim: %d)",
                self._model.get_sentence_embedding_dimension(),
            )
        return self._model

    def embed_papers(self, papers: List[Dict[str, Any]]) -> List[List[float]]:
        """
        Generate embeddings for a list of paper dicts.
        Concatenates title + abstract for a richer representation.

        Args:
            papers: List of normalised paper dicts from PaperLoader

        Returns:
            List of embedding vectors (one per paper, normalised)
        """
        model = self.get_model()
        texts = [
            f"{p.get('title', '')} [SEP] {p.get('abstract', '')}".strip()
            for p in papers
        ]

        all_embeddings: List[List[float]] = []
        for start in tqdm(range(0, len(texts), self.batch_size), desc="Embedding"):
            batch = texts[start: start + self.batch_size]
            vecs = model.encode(batch, normalize_embeddings=True, show_progress_bar=False)
            all_embeddings.extend(vecs.tolist())

        logger.info("Generated %d embeddings", len(all_embeddings))
        return all_embeddings

    def embed_query(self, query: str) -> List[float]:
        """
        Embed a single query string for retrieval.

        Args:
            query: Natural language query

        Returns:
            Normalised embedding vector
        """
        model = self.get_model()
        vec = model.encode(query, normalize_embeddings=True)
        return vec.tolist()
