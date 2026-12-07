CREATE TABLE IF NOT EXISTS jobs (
    id uuid PRIMARY KEY,
    owner text NOT NULL,
    idempotency_key text NOT NULL,
    request jsonb NOT NULL,
    config_version text NOT NULL,
    status text NOT NULL DEFAULT 'queued'
        CHECK (status IN ('queued', 'running', 'succeeded', 'failed', 'cancelled')),
    created_at timestamptz NOT NULL DEFAULT now(),
    started_at timestamptz,
    updated_at timestamptz NOT NULL DEFAULT now(),
    lease_until timestamptz,
    lease_token uuid,
    attempts integer NOT NULL DEFAULT 0,
    progress jsonb NOT NULL DEFAULT '[]',
    error text,
    UNIQUE (owner, idempotency_key)
);
CREATE INDEX IF NOT EXISTS jobs_queue_idx ON jobs (status, created_at);
CREATE INDEX IF NOT EXISTS jobs_owner_idx ON jobs (owner, created_at);

CREATE TABLE IF NOT EXISTS experiment_batches (
    id uuid PRIMARY KEY,
    owner text NOT NULL,
    idempotency_key text NOT NULL,
    request jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (owner, idempotency_key)
);
CREATE TABLE IF NOT EXISTS experiment_batch_jobs (
    batch_id uuid NOT NULL REFERENCES experiment_batches(id),
    job_id uuid NOT NULL UNIQUE REFERENCES jobs(id),
    position integer NOT NULL,
    PRIMARY KEY (batch_id, position)
);

CREATE TABLE IF NOT EXISTS query_translations (
    cache_key text PRIMARY KEY,
    query text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS papers (id uuid PRIMARY KEY);
CREATE TABLE IF NOT EXISTS paper_aliases (
    identifier text PRIMARY KEY,
    paper_id uuid NOT NULL REFERENCES papers(id)
);
CREATE TABLE IF NOT EXISTS paper_versions (
    id uuid PRIMARY KEY,
    paper_id uuid NOT NULL REFERENCES papers(id),
    content_hash text NOT NULL UNIQUE,
    payload jsonb NOT NULL
);
CREATE TABLE IF NOT EXISTS paper_sources (
    paper_version_id uuid NOT NULL REFERENCES paper_versions(id),
    source text NOT NULL,
    url text NOT NULL,
    fetched_at timestamptz NOT NULL,
    PRIMARY KEY (paper_version_id, source, url)
);
CREATE TABLE IF NOT EXISTS retrieval_snapshots (
    id text PRIMARY KEY,
    payload jsonb NOT NULL
);
CREATE TABLE IF NOT EXISTS retrieval_snapshot_papers (
    snapshot_id text NOT NULL REFERENCES retrieval_snapshots(id),
    position integer NOT NULL,
    paper_version_id uuid NOT NULL REFERENCES paper_versions(id),
    PRIMARY KEY (snapshot_id, position)
);
CREATE TABLE IF NOT EXISTS runs (
    id uuid PRIMARY KEY,
    job_id uuid UNIQUE REFERENCES jobs(id),
    snapshot_id text REFERENCES retrieval_snapshots(id),
    payload jsonb NOT NULL
);
CREATE TABLE IF NOT EXISTS evidence_chunks (
    id uuid PRIMARY KEY,
    paper_version_id uuid NOT NULL REFERENCES paper_versions(id),
    abstract_start integer NOT NULL,
    abstract_end integer NOT NULL,
    excerpt text NOT NULL,
    extraction_version text NOT NULL
);
CREATE TABLE IF NOT EXISTS claim_evidence (
    run_id uuid NOT NULL REFERENCES runs(id),
    claim_index integer NOT NULL,
    chunk_id uuid REFERENCES evidence_chunks(id),
    payload jsonb NOT NULL,
    PRIMARY KEY (run_id, claim_index)
);
CREATE TABLE IF NOT EXISTS legacy_imports (
    legacy_id text PRIMARY KEY,
    content_hash text NOT NULL,
    object_id text,
    payload jsonb NOT NULL,
    imported_at timestamptz NOT NULL DEFAULT now()
);

-- Durable public literature corpus. User queries and result heads remain owner-scoped.
CREATE TABLE IF NOT EXISTS rag_documents (
    version_id uuid PRIMARY KEY REFERENCES paper_versions(id),
    title text NOT NULL,
    abstract text NOT NULL,
    evidence_scope text NOT NULL,
    search tsvector GENERATED ALWAYS AS (
        setweight(to_tsvector('english', title), 'A') || setweight(to_tsvector('english', abstract), 'B')
    ) STORED,
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS paper_versions_paper ON paper_versions(paper_id);
CREATE INDEX IF NOT EXISTS rag_documents_search ON rag_documents USING gin(search);
INSERT INTO rag_documents(version_id,title,abstract,evidence_scope,created_at)
SELECT id,coalesce(payload->>'title',''),coalesce(payload->>'abstract',''),
       coalesce(payload->>'evidence_scope', CASE WHEN coalesce(payload->>'abstract','')='' THEN 'metadata_only' ELSE 'abstract' END),
       coalesce((SELECT max(fetched_at) FROM paper_sources WHERE paper_version_id=paper_versions.id),now())
FROM paper_versions WHERE NOT EXISTS(SELECT 1 FROM rag_documents d WHERE d.version_id=paper_versions.id)
ON CONFLICT DO NOTHING;
CREATE TABLE IF NOT EXISTS rag_document_heads (
    paper_id uuid PRIMARY KEY REFERENCES papers(id),
    version_id uuid NOT NULL UNIQUE REFERENCES rag_documents(version_id)
);
INSERT INTO rag_document_heads(paper_id,version_id)
SELECT DISTINCT ON(p.paper_id) p.paper_id,d.version_id FROM rag_documents d JOIN paper_versions p ON p.id=d.version_id
WHERE NOT EXISTS(SELECT 1 FROM rag_document_heads h WHERE h.paper_id=p.paper_id)
ORDER BY p.paper_id,d.created_at DESC,d.version_id DESC ON CONFLICT DO NOTHING;

CREATE TABLE IF NOT EXISTS rag_embedding_profiles (
    id text PRIMARY KEY, config jsonb NOT NULL, dimensions integer NOT NULL CHECK(dimensions BETWEEN 1 AND 16000)
);
CREATE TABLE IF NOT EXISTS rag_embeddings (
    profile_id text NOT NULL REFERENCES rag_embedding_profiles(id),
    input_hash text NOT NULL,
    dimensions integer NOT NULL,
    vector_values double precision[] NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY(profile_id,input_hash),
    CHECK(cardinality(vector_values)=dimensions)
);
CREATE TABLE IF NOT EXISTS rag_document_embeddings (
    version_id uuid NOT NULL REFERENCES rag_documents(version_id),
    profile_id text NOT NULL,
    input_hash text NOT NULL,
    PRIMARY KEY(version_id,profile_id),
    FOREIGN KEY(profile_id,input_hash) REFERENCES rag_embeddings(profile_id,input_hash)
);
CREATE INDEX IF NOT EXISTS rag_document_embedding_profile ON rag_document_embeddings(profile_id,version_id);

-- Optional pgvector acceleration; array storage keeps migrations/recovery portable.
DO $$ BEGIN
  IF EXISTS(SELECT 1 FROM pg_extension WHERE extname='vector') THEN
    EXECUTE 'ALTER TABLE rag_embeddings ADD COLUMN IF NOT EXISTS embedding vector';
  END IF;
END $$;
CREATE OR REPLACE FUNCTION rag_cosine(a double precision[],b double precision[]) RETURNS double precision
LANGUAGE SQL IMMUTABLE STRICT PARALLEL SAFE AS $$
SELECT CASE WHEN cardinality(a)=cardinality(b) THEN
  (SELECT sum(x*y)/nullif(sqrt(sum(x*x)*sum(y*y)),0) FROM unnest(a,b) AS v(x,y)) ELSE NULL END
$$;
CREATE TABLE IF NOT EXISTS rag_candidate_pools (
    id uuid PRIMARY KEY, owner text NOT NULL, query_key text NOT NULL,
    query text NOT NULL, payload jsonb NOT NULL, created_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS rag_pool_items (
    pool_id uuid NOT NULL REFERENCES rag_candidate_pools(id),
    version_id uuid NOT NULL REFERENCES rag_documents(version_id),
    position integer NOT NULL,
    PRIMARY KEY(pool_id,position), UNIQUE(pool_id,version_id)
);
CREATE TABLE IF NOT EXISTS rag_query_heads (
    owner text NOT NULL, query_key text NOT NULL,
    pool_id uuid NOT NULL REFERENCES rag_candidate_pools(id),
    PRIMARY KEY(owner,query_key)
);
CREATE TABLE IF NOT EXISTS rag_rankings (
    id text PRIMARY KEY REFERENCES retrieval_snapshots(id),
    owner text NOT NULL,
    pool_id uuid NOT NULL REFERENCES rag_candidate_pools(id),
    rank_key text NOT NULL,
    payload jsonb NOT NULL,
    UNIQUE(owner,pool_id,rank_key)
);
-- Full-text objects are immutable. Original files live in a persistent volume;
-- extracted pages and citation offsets remain independently inspectable in PostgreSQL.
CREATE TABLE IF NOT EXISTS fulltext_documents (
    id uuid PRIMARY KEY,
    paper_version_id uuid NOT NULL REFERENCES paper_versions(id),
    policy text NOT NULL,
    payload jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS fulltext_paper_policy ON fulltext_documents(paper_version_id,policy);
CREATE TABLE IF NOT EXISTS fulltext_chunks (
    id uuid PRIMARY KEY,
    document_id uuid NOT NULL REFERENCES fulltext_documents(id),
    payload jsonb NOT NULL
);
CREATE INDEX IF NOT EXISTS fulltext_chunks_document ON fulltext_chunks(document_id);
CREATE TABLE IF NOT EXISTS fulltext_chunk_embeddings (
    chunk_id uuid NOT NULL REFERENCES fulltext_chunks(id),
    profile_id text NOT NULL,
    input_hash text NOT NULL,
    PRIMARY KEY(chunk_id,profile_id),
    FOREIGN KEY(profile_id,input_hash) REFERENCES rag_embeddings(profile_id,input_hash)
);
CREATE TABLE IF NOT EXISTS fulltext_claim_links (
    run_id uuid NOT NULL,
    claim_index integer NOT NULL,
    chunk_id uuid NOT NULL REFERENCES fulltext_chunks(id),
    source_start integer NOT NULL,
    source_end integer NOT NULL,
    PRIMARY KEY(run_id,claim_index),
    FOREIGN KEY(run_id,claim_index) REFERENCES claim_evidence(run_id,claim_index)
);
CREATE TABLE IF NOT EXISTS native_tool_capabilities (
    id text PRIMARY KEY,
    verified boolean NOT NULL,
    verified_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS native_tool_probes (
    id uuid PRIMARY KEY,
    model text NOT NULL,
    progress jsonb NOT NULL DEFAULT '[]',
    status text NOT NULL DEFAULT 'running',
    created_at timestamptz NOT NULL DEFAULT now()
);
