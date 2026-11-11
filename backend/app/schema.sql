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
