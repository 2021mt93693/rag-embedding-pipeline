-- RAG Embedding Pipeline: tracking table for embedded papers.
-- Applied to the same 'academic_papers' database used by the harvester.

CREATE TABLE IF NOT EXISTS embedded_papers (
    id SERIAL PRIMARY KEY,
    source VARCHAR(50) NOT NULL,
    paper_id VARCHAR(255) NOT NULL,
    content_hash VARCHAR(64) NOT NULL,
    embedding_model VARCHAR(255) NOT NULL,
    chroma_id VARCHAR(255) NOT NULL,
    embedded_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_datetime TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    status VARCHAR(20) NOT NULL DEFAULT 'active',
    UNIQUE(source, paper_id)
);

CREATE INDEX IF NOT EXISTS idx_ep_source ON embedded_papers(source);
CREATE INDEX IF NOT EXISTS idx_ep_paper_id ON embedded_papers(paper_id);
CREATE INDEX IF NOT EXISTS idx_ep_status ON embedded_papers(status);
CREATE INDEX IF NOT EXISTS idx_ep_embedded_at ON embedded_papers(embedded_at);
CREATE INDEX IF NOT EXISTS idx_ep_source_paper_id ON embedded_papers(source, paper_id);

COMMENT ON TABLE embedded_papers IS 'Tracks which harvested papers have been embedded and indexed for RAG retrieval';
COMMENT ON COLUMN embedded_papers.source IS 'Source of the paper (arxiv, semantic_scholar, s2orc)';
COMMENT ON COLUMN embedded_papers.paper_id IS 'Unique identifier from the source system';
COMMENT ON COLUMN embedded_papers.content_hash IS 'SHA-256 hash of title+abstract; used to detect content changes';
COMMENT ON COLUMN embedded_papers.embedding_model IS 'Model name used for embedding (e.g. all-MiniLM-L6-v2)';
COMMENT ON COLUMN embedded_papers.chroma_id IS 'Document ID as stored in ChromaDB (same as paper_id)';
COMMENT ON COLUMN embedded_papers.status IS 'Status: active | reindex_needed | deleted';
