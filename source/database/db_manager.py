"""
Database manager for handling PostgreSQL operations.
Mirrors the interface of academic-paper-harvester's DatabaseManager,
adding methods specific to the embedded_papers tracking table.
"""
import logging
from datetime import datetime
from typing import Any, Dict, List, Optional

import psycopg2
import psycopg2.extras
from psycopg2.extras import RealDictCursor

logger = logging.getLogger(__name__)


class DatabaseManager:
    """Manages database connections and operations for the embedding pipeline."""

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize database manager with configuration.

        Args:
            config: Database configuration dictionary
        """
        self.config = config
        self.connection = None

    def connect(self):
        """Establish database connection."""
        try:
            self.connection = psycopg2.connect(
                host=self.config['host'],
                port=self.config['port'],
                dbname=self.config['dbname'],
                user=self.config['user'],
                password=self.config['password'],
            )
            logger.info("Database connection established")
        except Exception as e:
            logger.error(f"Failed to connect to database: {e}")
            raise

    def disconnect(self):
        """Close database connection."""
        if self.connection:
            self.connection.close()
            logger.info("Database connection closed")

    def initialize_schema(self, schema_file: str):
        """
        Initialize database schema from SQL file.

        Args:
            schema_file: Path to the SQL schema file
        """
        try:
            with open(schema_file, 'r') as f:
                schema_sql = f.read()
            with self.connection.cursor() as cursor:
                cursor.execute(schema_sql)
                self.connection.commit()
            logger.info("Database schema initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize schema: {e}")
            self.connection.rollback()
            raise

    # ── embedded_papers operations ────────────────────────────────────────────

    def paper_exists(self, source: str, paper_id: str, content_hash: str) -> Optional[Dict[str, Any]]:
        """
        Check if a paper has already been embedded.

        Returns the existing record if found (regardless of hash match),
        or None if no record exists.  Mirrors harvester's paper_exists()
        so the embedding manager can use the same check pattern.

        Args:
            source: Source of the paper
            paper_id: Paper identifier
            content_hash: SHA-256 hash of title+abstract

        Returns:
            Existing embedded_papers record as dict, or None
        """
        query = """
            SELECT * FROM embedded_papers
            WHERE source = %s AND paper_id = %s
            LIMIT 1
        """
        try:
            with self.connection.cursor(cursor_factory=RealDictCursor) as cursor:
                cursor.execute(query, (source, paper_id))
                result = cursor.fetchone()
                if result and result['content_hash'] == content_hash:
                    logger.debug(f"Paper {paper_id} already embedded with same content")
                    return dict(result)
                elif result:
                    logger.debug(f"Paper {paper_id} exists but content has changed — will re-embed")
                    return dict(result)
                return None
        except Exception as e:
            logger.error(f"Error checking paper existence: {e}")
            return None

    def insert_paper(self, paper_data: Dict[str, Any]) -> bool:
        """
        Upsert an embedded paper record.

        Method name mirrors harvester's insert_paper() for consistency.
        Uses ON CONFLICT upsert so re-runs are idempotent.

        Args:
            paper_data: Dict with keys: source, paper_id, content_hash,
                        embedding_model, chroma_id, status

        Returns:
            True if successful, False otherwise
        """
        query = """
            INSERT INTO embedded_papers
                (source, paper_id, content_hash, embedding_model, chroma_id,
                 embedded_at, updated_datetime, status)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (source, paper_id) DO UPDATE
                SET content_hash    = EXCLUDED.content_hash,
                    embedding_model = EXCLUDED.embedding_model,
                    chroma_id       = EXCLUDED.chroma_id,
                    updated_datetime = EXCLUDED.updated_datetime,
                    status          = EXCLUDED.status
        """
        try:
            now = datetime.now()
            with self.connection.cursor() as cursor:
                cursor.execute(query, (
                    paper_data['source'],
                    paper_data['paper_id'],
                    paper_data['content_hash'],
                    paper_data['embedding_model'],
                    paper_data['chroma_id'],
                    now,
                    now,
                    paper_data.get('status', 'active'),
                ))
                self.connection.commit()
            logger.info(f"Recorded embedding for {paper_data['paper_id']}")
            return True
        except Exception as e:
            logger.error(f"Error inserting embedded paper record: {e}")
            self.connection.rollback()
            return False

    def update_paper_status(self, source: str, paper_id: str, status: str) -> bool:
        """
        Update the status of an embedded paper record.

        Args:
            source: Source of the paper
            paper_id: Paper identifier
            status: New status value

        Returns:
            True if successful, False otherwise
        """
        query = """
            UPDATE embedded_papers
            SET status = %s, updated_datetime = %s
            WHERE source = %s AND paper_id = %s
        """
        try:
            with self.connection.cursor() as cursor:
                cursor.execute(query, (status, datetime.now(), source, paper_id))
                self.connection.commit()
            logger.info(f"Updated status for {paper_id} to {status}")
            return True
        except Exception as e:
            logger.error(f"Error updating paper status: {e}")
            self.connection.rollback()
            return False

    def get_all_embedded_ids(self) -> set:
        """
        Return the set of all active paper_ids that have been embedded.
        Used by the loader to skip already-processed papers.
        """
        try:
            with self.connection.cursor(cursor_factory=RealDictCursor) as cursor:
                cursor.execute(
                    "SELECT paper_id FROM embedded_papers WHERE status = 'active'"
                )
                return {row['paper_id'] for row in cursor.fetchall()}
        except Exception as e:
            logger.error(f"Error fetching embedded ids: {e}")
            return set()

    def get_statistics(self) -> List[Dict[str, Any]]:
        """
        Get per-source statistics about embedded papers.

        Returns:
            List of dicts with source, total_papers, unique_papers, last_updated
        """
        query = """
            SELECT
                source,
                COUNT(*) AS total_papers,
                COUNT(DISTINCT paper_id) AS unique_papers,
                MAX(updated_datetime) AS last_updated
            FROM embedded_papers
            WHERE status = 'active'
            GROUP BY source
            ORDER BY source
        """
        try:
            with self.connection.cursor(cursor_factory=RealDictCursor) as cursor:
                cursor.execute(query)
                return [dict(row) for row in cursor.fetchall()]
        except Exception as e:
            logger.error(f"Error retrieving statistics: {e}")
            return []
