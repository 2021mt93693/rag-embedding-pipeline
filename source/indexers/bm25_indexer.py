"""
BM25 sparse index builder and loader.
Serialised to disk so the rag-backend can load it without recomputing.
"""
import logging
import pickle
from pathlib import Path
from typing import Any, Dict, List, Tuple

from rank_bm25 import BM25Okapi

logger = logging.getLogger(__name__)


class BM25Indexer:
    """Builds and persists a BM25 sparse retrieval index."""

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the BM25 indexer.

        Args:
            config: Full application configuration
        """
        storage_cfg = config.get('storage', {})
        self.index_path = Path(storage_cfg.get('bm25_index', '../data/embeddings/bm25_index.pkl'))
        self.index_path.parent.mkdir(parents=True, exist_ok=True)

    def build_and_save(self, papers: List[Dict[str, Any]]) -> BM25Okapi:
        """
        Build a BM25 index from the given papers and persist it to disk.
        Always rebuilds from the full corpus to stay consistent with ChromaDB.

        Args:
            papers: All normalised paper dicts (new + previously embedded)

        Returns:
            The built BM25Okapi object
        """
        logger.info("Building BM25 index over %d papers", len(papers))
        corpus = [self._tokenise(f"{p.get('title', '')} {p.get('abstract', '')}") for p in papers]
        bm25 = BM25Okapi(corpus)
        payload = {'bm25': bm25, 'papers': papers}
        with open(self.index_path, 'wb') as f:
            pickle.dump(payload, f)
        logger.info("BM25 index saved to %s", self.index_path)
        return bm25

    def load(self) -> Tuple[BM25Okapi, List[Dict[str, Any]]]:
        """
        Load the BM25 index and associated paper list from disk.

        Returns:
            Tuple of (BM25Okapi, list of paper dicts)

        Raises:
            FileNotFoundError: If the index has not been built yet
        """
        if not self.index_path.exists():
            raise FileNotFoundError(
                f"BM25 index not found at {self.index_path}. Run the pipeline first."
            )
        with open(self.index_path, 'rb') as f:
            payload = pickle.load(f)
        bm25: BM25Okapi = payload['bm25']
        papers: List[Dict[str, Any]] = payload['papers']
        logger.info("Loaded BM25 index (%d documents)", len(papers))
        return bm25, papers

    def search(
        self,
        bm25: BM25Okapi,
        papers: List[Dict[str, Any]],
        query: str,
        top_k: int = 20,
    ) -> List[Dict[str, Any]]:
        """
        Return top-k papers ranked by BM25 score.

        Args:
            bm25: Loaded BM25Okapi object
            papers: Paper list corresponding to the index
            query: Natural language query string
            top_k: Maximum number of results

        Returns:
            List of paper dicts with an added 'bm25_score' field
        """
        tokens = self._tokenise(query)
        scores = bm25.get_scores(tokens)
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:top_k]
        results = []
        for idx, score in ranked:
            if score > 0:
                entry = papers[idx].copy()
                entry['bm25_score'] = float(score)
                results.append(entry)
        return results

    @staticmethod
    def _tokenise(text: str) -> List[str]:
        return text.lower().split()
