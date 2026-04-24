#!/usr/bin/env python3
"""
RAG Embedding Pipeline - Main Application Entry Point

Generates semantic embeddings for harvested academic papers and
indexes them in ChromaDB (dense) and BM25 (sparse) for RAG retrieval.
"""
import argparse
import logging
import os
import sys

import yaml

from source.database import DatabaseManager
from source.embedding_manager import EmbeddingManager


def setup_logging(config: dict):
    log_cfg = config.get('logging', {})
    log_level = getattr(logging, log_cfg.get('level', 'INFO'))
    log_format = log_cfg.get('format', '%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    log_file = log_cfg.get('file', 'pipeline.log')

    logging.basicConfig(
        level=log_level,
        format=log_format,
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(sys.stdout),
        ],
    )
    # Suppress noisy ChromaDB telemetry errors
    logging.getLogger('chromadb.telemetry').setLevel(logging.CRITICAL)
    logging.getLogger(__name__).info("Logging initialized")


def load_config(config_path: str) -> dict:
    try:
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    except Exception as e:
        print(f"Error loading configuration: {e}")
        sys.exit(1)


def initialize_database(db_config: dict, schema_file: str) -> DatabaseManager:
    db_manager = DatabaseManager(db_config)
    db_manager.connect()
    if os.path.exists(schema_file):
        db_manager.initialize_schema(schema_file)
    else:
        logging.warning(f"Schema file not found: {schema_file}")
    return db_manager


def run_index(config: dict, force_reindex: bool = False):
    """Run the embedding pipeline (incremental or full re-index)."""
    logger = logging.getLogger(__name__)
    logger.info("Starting embedding pipeline (reindex=%s)", force_reindex)

    db_manager = initialize_database(config['database'], 'schema_embedding.sql')
    try:
        manager = EmbeddingManager(config, db_manager)
        stats = manager.run_index(force_reindex=force_reindex)

        logger.info("=" * 80)
        logger.info("EMBEDDING RESULTS:")
        logger.info("=" * 80)
        logger.info("  New papers embedded : %d", stats['new_papers'])
        logger.info("  Total in ChromaDB   : %d", stats['total_chroma_docs'])
        logger.info("  Total in BM25       : %d", stats['total_bm25_docs'])
        logger.info("  Errors              : %d", stats['errors'])
        logger.info("=" * 80)
    finally:
        db_manager.disconnect()


def show_status(config: dict):
    """Show current index statistics."""
    db_manager = initialize_database(config['database'], 'schema_embedding.sql')
    try:
        manager = EmbeddingManager(config, db_manager)

        print("\n" + "=" * 80)
        print("RAG EMBEDDING PIPELINE - STATUS")
        print("=" * 80)

        from source.indexers import ChromaIndexer, BM25Indexer
        from pathlib import Path

        chroma = ChromaIndexer(config)
        bm25_path = Path(config.get('storage', {}).get('bm25_index', '../data/embeddings/bm25_index.pkl'))

        print(f"\n  Embedding model  : {config.get('embedding', {}).get('model', 'N/A')}")
        print(f"  ChromaDB docs    : {chroma.count()}")
        print(f"  BM25 index       : {'exists' if bm25_path.exists() else 'NOT FOUND'}")

        print("\n  Database Statistics (embedded_papers):")
        stats = manager.get_statistics()
        if stats:
            for row in stats:
                print(f"    Source: {row.get('source')}")
                print(f"      Total papers  : {row.get('total_papers')}")
                print(f"      Unique papers : {row.get('unique_papers')}")
                print(f"      Last updated  : {row.get('last_updated')}")
        else:
            print("    No papers embedded yet")

        print("=" * 80 + "\n")
    finally:
        db_manager.disconnect()


def main():
    parser = argparse.ArgumentParser(
        description='RAG Embedding Pipeline',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Embed new papers incrementally
  python main.py --index

  # Force re-embed all papers (e.g. after changing the model)
  python main.py --index --reindex

  # Show current index statistics
  python main.py --status

  # Initialize database schema only
  python main.py --init-db
        """,
    )

    parser.add_argument('--config', type=str, default='config.yaml',
                        help='Path to configuration file (default: config.yaml)')
    parser.add_argument('--index', action='store_true',
                        help='Run embedding pipeline (incremental by default)')
    parser.add_argument('--reindex', action='store_true',
                        help='Force re-embed all papers (use with --index)')
    parser.add_argument('--status', action='store_true',
                        help='Show index statistics')
    parser.add_argument('--init-db', action='store_true',
                        help='Initialize database schema only')

    args = parser.parse_args()
    config = load_config(args.config)
    setup_logging(config)

    logger = logging.getLogger(__name__)
    logger.info("RAG Embedding Pipeline started")

    if args.init_db:
        logger.info("Initializing database schema...")
        db_manager = initialize_database(config['database'], 'schema_embedding.sql')
        db_manager.disconnect()
        logger.info("Database initialization complete")

    elif args.status:
        show_status(config)

    elif args.index:
        run_index(config, force_reindex=args.reindex)

    else:
        parser.print_help()
        print("\nNo action specified. Use --index, --status, or --init-db")


if __name__ == '__main__':
    main()
