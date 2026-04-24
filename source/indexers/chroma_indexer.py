"""
ChromaDB vector store wrapper.
Handles initialisation, upserting embeddings, and similarity queries.
"""
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import chromadb
from chromadb.config import Settings

logger = logging.getLogger(__name__)


class ChromaIndexer:
    """Manages the ChromaDB persistent vector index."""

    COLLECTION_NAME = 'academic_papers'

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the ChromaDB indexer.

        Args:
            config: Full application configuration
        """
        storage_cfg = config.get('storage', {})
        self.chroma_dir = Path(storage_cfg.get('chroma_dir', '../data/embeddings/chroma_db'))
        self.chroma_dir.mkdir(parents=True, exist_ok=True)
        self._collection: Optional[chromadb.Collection] = None

    def get_collection(self) -> chromadb.Collection:
        """Return (or create) the persistent ChromaDB collection."""
        if self._collection is None:
            client = chromadb.PersistentClient(
                path=str(self.chroma_dir),
                settings=Settings(anonymized_telemetry=False),
            )
            self._collection = client.get_or_create_collection(
                name=self.COLLECTION_NAME,
                metadata={'hnsw:space': 'cosine'},
            )
            logger.info(
                "ChromaDB collection '%s' ready — %d documents",
                self.COLLECTION_NAME,
                self._collection.count(),
            )
        return self._collection

    def upsert_papers(
        self,
        papers: List[Dict[str, Any]],
        embeddings: List[List[float]],
    ) -> None:
        """
        Upsert papers and their embeddings into ChromaDB.
        Uses paper_id as the document ID so re-runs are idempotent.

        Args:
            papers: Normalised paper dicts from PaperLoader
            embeddings: Corresponding embedding vectors
        """
        if not papers:
            return
        collection = self.get_collection()
        collection.upsert(
            ids=[p['paper_id'] for p in papers],
            embeddings=embeddings,
            documents=[p['abstract'] for p in papers],
            metadatas=[self._build_metadata(p) for p in papers],
        )
        logger.info("Upserted %d documents into ChromaDB", len(papers))

    def count(self) -> int:
        """Return total number of documents in the collection."""
        return self.get_collection().count()

    def query(
        self,
        query_embedding: List[float],
        n_results: int = 10,
        where: Optional[Dict] = None,
    ) -> Dict[str, Any]:
        """
        Query ChromaDB by embedding vector.

        Args:
            query_embedding: Normalised query embedding
            n_results: Number of results to return
            where: Optional ChromaDB metadata filter dict

        Returns:
            Raw ChromaDB results dict
        """
        collection = self.get_collection()
        kwargs: Dict[str, Any] = {
            'query_embeddings': [query_embedding],
            'n_results': n_results,
        }
        if where:
            kwargs['where'] = where
        return collection.query(**kwargs)

    @staticmethod
    def _build_metadata(paper: Dict[str, Any]) -> Dict[str, Any]:
        """Flatten paper fields to ChromaDB-compatible metadata (str/int/float only)."""
        categories = paper.get('categories') or []
        return {
            'source':          paper.get('source', ''),
            'title':           paper.get('title', ''),
            'authors':         paper.get('authors', ''),
            'published_year':  int(paper.get('published_year') or 0),
            'published_date':  paper.get('published_date', ''),
            'categories':      ', '.join(categories) if isinstance(categories, list) else str(categories),
            'url':             paper.get('url', ''),
            'doi':             paper.get('doi', ''),
            'arxiv_id':        paper.get('arxiv_id', ''),
            'citation_count':  int(paper.get('citation_count') or 0),
            'reference_count': int(paper.get('reference_count') or 0),
        }
