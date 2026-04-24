"""
Paper loader: reads harvested JSON files from all three source directories,
normalises them into a unified schema, and filters out already-embedded papers
by consulting the embedded_papers tracking table via DatabaseManager.
"""
import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Dict, Iterator, List

from source.database import DatabaseManager

logger = logging.getLogger(__name__)


class PaperLoader:
    """Loads and normalises academic papers from harvested JSON files."""

    def __init__(self, config: Dict[str, Any], db_manager: DatabaseManager):
        """
        Initialize the loader.

        Args:
            config: Full application configuration
            db_manager: DatabaseManager instance (connection already open)
        """
        self.db_manager = db_manager
        harvester_cfg = config.get('harvester', {})
        root = Path(harvester_cfg.get('data_root', '../data/harvested'))
        subdirs = harvester_cfg.get('sources', {})
        self.source_dirs: Dict[str, Path] = {
            'arxiv':            root / subdirs.get('arxiv',            'arxiv_papers'),
            'semantic_scholar': root / subdirs.get('semantic_scholar', 'semantic_scholar_papers'),
            's2orc':            root / subdirs.get('s2orc',            's2orc_papers'),
        }

    # ── public interface ──────────────────────────────────────────────────────

    def load_new_papers(self) -> List[Dict[str, Any]]:
        """
        Return papers not yet embedded (incremental run).
        Skips paper_ids already present in the embedded_papers table.
        """
        already_done = self.db_manager.get_all_embedded_ids()
        logger.info("Found %d already-embedded papers in tracking DB", len(already_done))
        return self._load(skip_ids=already_done)

    def load_all_papers(self) -> List[Dict[str, Any]]:
        """Return all papers (used for BM25 rebuild and force re-index)."""
        return self._load(skip_ids=set())

    # ── internals ─────────────────────────────────────────────────────────────

    def _load(self, skip_ids: set) -> List[Dict[str, Any]]:
        seen_abstracts: set = set()
        papers: List[Dict[str, Any]] = []

        for source, directory in self.source_dirs.items():
            if not directory.exists():
                logger.warning("Source directory not found: %s", directory)
                continue
            files = sorted(directory.glob("*.json"))
            logger.info("Scanning %d files in '%s'", len(files), source)
            for path in files:
                paper = self._load_file(path, source)
                if paper is None:
                    continue
                if paper['paper_id'] in skip_ids:
                    continue
                key = paper['abstract'][:200]
                if key in seen_abstracts:
                    logger.debug("Duplicate abstract — skipping %s", paper['paper_id'])
                    continue
                seen_abstracts.add(key)
                papers.append(paper)

        logger.info("Loaded %d papers", len(papers))
        return papers

    @staticmethod
    def _load_file(path: Path, source: str) -> Dict[str, Any] | None:
        try:
            raw = json.loads(path.read_text(encoding='utf-8'))
        except Exception as exc:
            logger.warning("Skipping %s — JSON parse error: %s", path.name, exc)
            return None

        meta = raw.get('metadata') or raw
        abstract = ' '.join((meta.get('abstract') or '').split())
        if not abstract:
            logger.debug("Skipping %s — empty abstract", path.name)
            return None

        paper_id = str(meta.get('paper_id', path.stem))
        content_hash = hashlib.sha256(
            f"{meta.get('title', '')}{abstract}".encode()
        ).hexdigest()

        return {
            'paper_id':        paper_id,
            'source':          source,
            'content_hash':    content_hash,
            'title':           ' '.join((meta.get('title') or '').split()),
            'authors':         ' '.join((meta.get('authors') or '').split()),
            'abstract':        abstract,
            'published_year':  meta.get('published_year') or meta.get('year'),
            'published_date':  str(meta.get('published_date') or ''),
            'categories':      meta.get('categories') or [],
            'url':             meta.get('url') or '',
            'doi':             meta.get('doi') or '',
            'arxiv_id':        meta.get('arxiv_id') or '',
            'citation_count':  int(meta.get('citation_count') or 0),
            'reference_count': int(meta.get('reference_count') or 0),
        }
