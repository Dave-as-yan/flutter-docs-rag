CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id     text PRIMARY KEY,
    source       text NOT NULL,
    url          text NOT NULL,
    title        text NOT NULL,
    heading_path text[] NOT NULL,
    headings     text NOT NULL,  -- heading_path joined; generated columns need immutable input
    content      text NOT NULL,
    embedding    vector(384) NOT NULL,
    -- Headings weigh more than body text in keyword search.
    tsv tsvector GENERATED ALWAYS AS (
        setweight(to_tsvector('english'::regconfig, headings), 'A') ||
        setweight(to_tsvector('english'::regconfig, content), 'B')
    ) STORED
);

CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS chunks_tsv_gin ON chunks USING gin (tsv);
