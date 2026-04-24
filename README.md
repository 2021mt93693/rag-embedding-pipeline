# RAG Embedding Pipeline

Generates semantic embeddings for harvested academic papers and indexes them in
**ChromaDB** (dense vector search) and **BM25** (sparse keyword search).
This is component 2 of the RAG System for Academic Content Discovery dissertation.

## Project Structure

```
rag-embedding-pipeline/
├── main.py                          # Main entry point
├── config.yaml                      # Configuration
├── schema_embedding.sql             # Database schema (embedded_papers table)
├── requirements.txt                 # Dependencies
├── setup.sh                         # Setup script
├── test_installation.py             # Installation verification
├── README.md
└── source/
    ├── embedding_manager.py         # Coordinator (mirrors HarvestManager)
    ├── database/
    │   └── db_manager.py            # PostgreSQL manager (same interface as harvester)
    ├── loaders/
    │   └── paper_loader.py          # Loads JSON files from harvester output
    ├── embedders/
    │   └── sentence_transformer_embedder.py  # Embedding generation
    └── indexers/
        ├── chroma_indexer.py        # ChromaDB vector index
        └── bm25_indexer.py          # BM25 sparse index
```

## Setup

```bash
sh setup.sh
```

## Usage

```bash
# Initialize database schema
python main.py --init-db

# Embed new papers (incremental — skips already-embedded)
python main.py --index

# Force re-embed all papers (e.g. after changing the model)
python main.py --index --reindex

# Check index statistics
python main.py --status
```

## Incremental Indexing

The pipeline tracks embedded papers in a PostgreSQL table (`embedded_papers`) in the
same database used by the harvester (`academic_papers`). On each run it only processes
papers not yet in that table, then rebuilds the BM25 index from the full corpus.

## Output Artefacts

| File | Description |
|------|-------------|
| `../data/embeddings/chroma_db/` | ChromaDB persistent vector store |
| `../data/embeddings/bm25_index.pkl` | Serialised BM25Okapi index + paper list |

Both artefacts are consumed by the `rag-backend` service.
