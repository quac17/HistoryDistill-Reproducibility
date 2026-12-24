-- Bốn quan hệ RESIDED_AT, SUCCEEDED, MEMBER_OF, GOVERNED và cột loại gắn bó.
-- Sửa tại chỗ cho database đã tạo bằng bản 001 cũ. Chạy lại không đổi gì. Không xóa dữ liệu.

ALTER TABLE entity_relations ADD COLUMN IF NOT EXISTS place_role VARCHAR(20);

ALTER TABLE entity_relations DROP CONSTRAINT IF EXISTS entity_relations_relation_type_check;
ALTER TABLE entity_relations ADD CONSTRAINT entity_relations_relation_type_check CHECK (relation_type IN (
    'FAMILY_RELATION', 'TEACHER_OF', 'ALLIED_WITH', 'RIVAL_OF',
    'RULED', 'SERVED_IN', 'FOUNDED', 'REBELLED_AGAINST',
    'AUTHORED', 'COMMEMORATED',
    'CAUSED', 'PRECEDED', 'SUB_EVENT_OF',
    'COMMANDED', 'PARTICIPATED_IN', 'OPPOSED_IN', 'TOOK_PLACE_AT',
    'OCCURRED_DURING', 'EMPLOYED_STRATEGY', 'LEFT_HERITAGE', 'SUPPORTS',
    'LOCATED_IN', 'CAPITAL_OF', 'INFLUENCED_BY',
    'RESIDED_AT', 'SUCCEEDED', 'MEMBER_OF', 'GOVERNED'
));

ALTER TABLE entity_relations DROP CONSTRAINT IF EXISTS entity_relations_place_role_check;
ALTER TABLE entity_relations ADD CONSTRAINT entity_relations_place_role_check CHECK (
    (relation_type = 'RESIDED_AT' AND place_role IN (
        'RESIDENCE', 'FIEF', 'HOMETOWN', 'BIRTHPLACE', 'DEATHPLACE', 'BURIAL'
    ))
    OR (relation_type <> 'RESIDED_AT' AND place_role IS NULL)
);
