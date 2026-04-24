#!/usr/bin/env python3
"""
Installation verification script for RAG Embedding Pipeline.
Mirrors test_installation.py in academic-paper-harvester.
"""
import sys


def check(label: str, fn):
    try:
        fn()
        print(f"  ✓ {label}")
        return True
    except Exception as e:
        print(f"  ✗ {label}: {e}")
        return False


def main():
    print("\n==========================================")
    print("RAG Embedding Pipeline - Installation Check")
    print("==========================================\n")

    passed = 0
    total = 0

    def run(label, fn):
        nonlocal passed, total
        total += 1
        if check(label, fn):
            passed += 1

    # Python version
    run("Python 3.12+", lambda: (
        None if sys.version_info >= (3, 12)
        else (_ for _ in ()).throw(RuntimeError(f"Python {sys.version} is too old"))
    ))

    # Dependencies
    run("sentence-transformers", lambda: __import__('sentence_transformers'))
    run("chromadb",              lambda: __import__('chromadb'))
    run("rank-bm25",             lambda: __import__('rank_bm25'))
    run("psycopg2",              lambda: __import__('psycopg2'))
    run("pyyaml",                lambda: __import__('yaml'))
    run("tqdm",                  lambda: __import__('tqdm'))

    # Configuration
    def check_config():
        import yaml
        with open('config.yaml') as f:
            cfg = yaml.safe_load(f)
        assert 'database' in cfg, "Missing 'database' section"
        assert 'embedding' in cfg, "Missing 'embedding' section"
    run("config.yaml valid", check_config)

    # Database connection
    def check_db():
        import yaml
        from source.database import DatabaseManager
        with open('config.yaml') as f:
            cfg = yaml.safe_load(f)
        db = DatabaseManager(cfg['database'])
        db.connect()
        db.disconnect()
    run("Database connection", check_db)

    # Schema
    def check_schema():
        import yaml
        from source.database import DatabaseManager
        with open('config.yaml') as f:
            cfg = yaml.safe_load(f)
        db = DatabaseManager(cfg['database'])
        db.connect()
        db.initialize_schema('schema_embedding.sql')
        db.disconnect()
    run("Schema initialized", check_schema)

    # Source directories
    def check_dirs():
        import yaml
        from pathlib import Path
        with open('config.yaml') as f:
            cfg = yaml.safe_load(f)
        h = cfg.get('harvester', {})
        root = Path(h.get('data_root', '../data/harvested'))
        assert root.exists(), f"Harvester data root not found: {root}"
    run("Harvester data directories", check_dirs)

    print(f"\n{passed}/{total} checks passed")
    print("==========================================\n")
    return 0 if passed == total else 1


if __name__ == '__main__':
    sys.exit(main())
