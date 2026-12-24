-- Additive migration 002 cho Luồng 2 (F2_ver1): Chỉ mục truy xuất lai & Hai trục độ tin cậy V2.
-- Tuyệt đối chỉ bổ sung (ADD COLUMN IF NOT EXISTS / CREATE INDEX IF NOT EXISTS), KHÔNG xóa/reset dữ liệu.

CREATE EXTENSION IF NOT EXISTS unaccent;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

-- 1. Mở rộng ref_source_credibility cho mô hình hai trục Giáo dục - Sử học V2 (r_hist, p_edu, a_ref)
ALTER TABLE ref_source_credibility
    ADD COLUMN IF NOT EXISTS r_hist NUMERIC(4, 2) CHECK (r_hist IS NULL OR (r_hist >= 0 AND r_hist <= 1)),
    ADD COLUMN IF NOT EXISTS p_edu NUMERIC(4, 2) CHECK (p_edu IS NULL OR (p_edu >= 0 AND p_edu <= 1)),
    ADD COLUMN IF NOT EXISTS a_ref NUMERIC(4, 2) CHECK (a_ref IS NULL OR (a_ref >= 0 AND a_ref <= 1)),
    ADD COLUMN IF NOT EXISTS is_folk BOOLEAN NOT NULL DEFAULT FALSE,
    ADD COLUMN IF NOT EXISTS is_edu_standard BOOLEAN NOT NULL DEFAULT FALSE,
    ADD COLUMN IF NOT EXISTS tier_label VARCHAR(80);

-- 2. Mở rộng raw_documents để lưu tọa độ trích dẫn chuẩn hóa (không bịa số trang: NULL nếu chưa có)
ALTER TABLE raw_documents
    ADD COLUMN IF NOT EXISTS section_title TEXT,
    ADD COLUMN IF NOT EXISTS page_start INT,
    ADD COLUMN IF NOT EXISTS page_end INT,
    ADD COLUMN IF NOT EXISTS citation JSONB NOT NULL DEFAULT '{}'::jsonb,
    ADD COLUMN IF NOT EXISTS context_year INT,
    ADD COLUMN IF NOT EXISTS search_tsv tsvector GENERATED ALWAYS AS (
        to_tsvector('simple', coalesce(text, '') || ' ' || coalesce(section_title, ''))
    ) STORED;

CREATE INDEX IF NOT EXISTS idx_raw_documents_search_tsv
    ON raw_documents USING gin (search_tsv);

CREATE INDEX IF NOT EXISTS idx_raw_documents_text_trgm
    ON raw_documents USING gin (text gin_trgm_ops);

CREATE INDEX IF NOT EXISTS idx_raw_documents_source_year
    ON raw_documents (source_id, context_year);

-- 3. Chỉ mục tăng tốc duyệt cạnh 1-2 hop & chứng cứ trích xuất cho Luồng 2
CREATE INDEX IF NOT EXISTS idx_entity_relations_head_type
    ON entity_relations (head_id, relation_type);

CREATE INDEX IF NOT EXISTS idx_entity_relations_tail_type
    ON entity_relations (tail_id, relation_type);

CREATE INDEX IF NOT EXISTS idx_entity_relations_chunks_gin
    ON entity_relations USING gin (source_chunk_ids);
