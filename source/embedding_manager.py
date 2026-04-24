"""
Embedding manager: coordinates the loader, embedder, and indexers.
Mirrors the role of HarvestManager in academic-paper-harvester.
"""
import logging
from typing import Any, Dict, List

from source.database import DatabaseManager
from source.loaders import PaperLoader
from source.embedders import SentenceTransformerEmbedder
from source.indexers import ChromaIndexer, BM25Indexer

logger = logging.getLogger(__name__)


class EmbeddingManager:
    """Manages and coordinates the full embedding pipeline."""

    def __init__(self, config: Dict[str, Any], db_manager: DatabaseManager):
        """
        Initialize the embedding manager.

        Args:
            config: Full application configuration
            db_manager: DatabaseManager instance (connection already open)
        """
        self.config = config
        self.db_manager = db_manager
        self.loader = PaperLoader(config, db_manager)
        self.embedder = SentenceTransformerEmbedder(config)
        self.chroma = ChromaIndexer(config)
        self.bm25 = BM25Indexer(config)

    def run_index(self, force_reindex: bool = False) -> Dict[str, int]:
        """
        Run the embedding pipeline.

        In normal mode:   only embeds papers not yet in embedded_papers table.
        In reindex mode:  re-embeds all papers regardless of tracking DB.

        Steps:
          1. Load new (or all) papers from JSON files
          2. Generate embeddings
          3. Upsert into ChromaDB
          4. Record in embedded_papers tracking table
          5. Rebuild BM25 index from full corpus

        Args:
            force_reindex: If True, re-process all papers

        Returns:
            Stats dict: new_papers, errors, total_chroma_docs, total_bm25_docs
        """
        stats: Dict[str, int] = {'new_papers': 0, 'errors': 0}

        papers_to_embed: List[Dict[str, Any]] = (
            self.loader.load_all_papers() if force_reindex
            else self.loader.load_new_papers()
        )
        stats['new_papers'] = len(papers_to_embed)

        if papers_to_embed:
            logger.info("Generating embeddings for %d papers...", len(papers_to_embed))
            embeddings = self.embedder.embed_papers(papers_to_embed)

            self.chroma.upsert_papers(papers_to_embed, embeddings)

            model_name = self.embedder.model_name
            for paper in papers_to_embed:
                success = self.db_manager.insert_paper({
                    'source':          paper['source'],
                    'paper_id':        paper['paper_id'],
                    'content_hash':    paper['content_hash'],
                    'embedding_model': model_name,
                    'chroma_id':       paper['paper_id'],
                    'status':          'active',
                })
                if not success:
                    stats['errors'] += 1

            logger.info("Indexed %d new papers (%d errors)", len(papers_to_embed), stats['errors'])
        else:
            logger.info("No new papers to embed — index is up to date")

        # Rebuild BM25 from the full corpus every run so it stays in sync
        logger.info("Rebuilding BM25 index from full corpus...")
        all_papers = self.loader.load_all_papers()
        self.bm25.build_and_save(all_papers)

        stats['total_chroma_docs'] = self.chroma.count()
        stats['total_bm25_docs'] = len(all_papers)
        return stats

    def get_statistics(self) -> List[Dict[str, Any]]:
        """Return per-source embedding statistics from the database."""
        return self.db_manager.get_statistics()
