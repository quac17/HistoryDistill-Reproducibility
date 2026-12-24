-- Migration idempotent cho kiến trúc khử trùng lặp & nạp DB G2.
-- Chạy an toàn trên database đã khởi tạo từ 001_schema.sql.

ALTER TABLE dim_entities
    ADD COLUMN IF NOT EXISTS canonical_rank SMALLINT NOT NULL DEFAULT 5,
    ADD COLUMN IF NOT EXISTS is_locked_by_admin BOOLEAN NOT NULL DEFAULT FALSE,
    ADD COLUMN IF NOT EXISTS merged_into_id VARCHAR(20) REFERENCES dim_entities (entity_id),
    ADD COLUMN IF NOT EXISTS active_start_year INT,
    ADD COLUMN IF NOT EXISTS active_end_year INT,
    ADD COLUMN IF NOT EXISTS last_updated TIMESTAMPTZ NOT NULL DEFAULT now();

CREATE INDEX IF NOT EXISTS idx_dim_entities_active_type
    ON dim_entities (entity_type)
    WHERE merged_into_id IS NULL;

ALTER TABLE entity_aliases
    ADD COLUMN IF NOT EXISTS norm_alias VARCHAR(255),
    ADD COLUMN IF NOT EXISTS is_primary BOOLEAN NOT NULL DEFAULT FALSE,
    ADD COLUMN IF NOT EXISTS is_ambiguous BOOLEAN NOT NULL DEFAULT FALSE,
    ADD COLUMN IF NOT EXISTS source_chunk_id VARCHAR(100);

CREATE INDEX IF NOT EXISTS idx_entity_aliases_norm
    ON entity_aliases (norm_alias);
CREATE INDEX IF NOT EXISTS idx_entity_aliases_norm_trgm
    ON entity_aliases USING gin (norm_alias gin_trgm_ops);
CREATE UNIQUE INDEX IF NOT EXISTS idx_entity_aliases_primary_uniq
    ON entity_aliases (entity_id)
    WHERE is_primary = TRUE;

ALTER TABLE raw_documents
    ALTER COLUMN doc_id TYPE VARCHAR(100);
ALTER TABLE extraction_runs
    ALTER COLUMN doc_id TYPE VARCHAR(100);

ALTER TABLE entity_relations
    DROP CONSTRAINT IF EXISTS entity_relations_head_id_relation_type_tail_id_key;

CREATE UNIQUE INDEX IF NOT EXISTS idx_entity_relations_semantic_uniq
    ON entity_relations (head_id, relation_type, tail_id, COALESCE(role, ''), COALESCE(place_role, ''));

CREATE TABLE IF NOT EXISTS unresolved_mentions (
    mention_id BIGSERIAL PRIMARY KEY,
    doc_id VARCHAR(100) REFERENCES raw_documents (doc_id) ON DELETE SET NULL,
    local_id VARCHAR(64) NOT NULL,
    surface_text VARCHAR(255) NOT NULL,
    norm_surface VARCHAR(255) NOT NULL,
    entity_type VARCHAR(20) NOT NULL,
    context_year INT,
    candidate_scores JSONB NOT NULL DEFAULT '[]'::jsonb,
    pending_relations JSONB NOT NULL DEFAULT '[]'::jsonb,
    entity_payload JSONB NOT NULL DEFAULT '{}'::jsonb,
    resolution_status VARCHAR(20) NOT NULL DEFAULT 'FLAGGED' CHECK (
        resolution_status IN ('FLAGGED', 'RESOLVED_MERGED', 'RESOLVED_NEW', 'REJECTED')
    ),
    resolved_entity_id VARCHAR(20) REFERENCES dim_entities (entity_id),
    resolved_by VARCHAR(100),
    resolved_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_unresolved_mentions_status
    ON unresolved_mentions (resolution_status, entity_type);

CREATE TABLE IF NOT EXISTS entity_merge_audit (
    merge_id BIGSERIAL PRIMARY KEY,
    source_entity_id VARCHAR(20) NOT NULL REFERENCES dim_entities (entity_id),
    target_entity_id VARCHAR(20) NOT NULL REFERENCES dim_entities (entity_id),
    snapshot_before JSONB NOT NULL,
    reason TEXT,
    merged_by VARCHAR(100) NOT NULL DEFAULT 'system_g2',
    merged_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    unmerged_at TIMESTAMPTZ,
    unmerged_by VARCHAR(100),
    CHECK (source_entity_id <> target_entity_id)
);

CREATE TABLE IF NOT EXISTS graph_sync_outbox (
    outbox_id BIGSERIAL PRIMARY KEY,
    aggregate_kind VARCHAR(40) NOT NULL CHECK (
        aggregate_kind IN ('INGEST_BATCH', 'MERGE_ENTITY', 'UNMERGE_ENTITY', 'PROMOTE_MENTION')
    ),
    aggregate_key VARCHAR(120),
    payload JSONB NOT NULL,
    sync_status VARCHAR(20) NOT NULL DEFAULT 'PENDING' CHECK (
        sync_status IN ('PENDING', 'SYNCED', 'FAILED')
    ),
    retry_count INT NOT NULL DEFAULT 0,
    last_error TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    synced_at TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_graph_sync_outbox_status
    ON graph_sync_outbox (sync_status, outbox_id)
    WHERE sync_status IN ('PENDING', 'FAILED');
