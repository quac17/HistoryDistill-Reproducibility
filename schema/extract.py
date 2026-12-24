# -*- coding: utf-8 -*-
"""JSON trích xuất: danh sách chủ thể và danh sách quan hệ.

`local_id` chỉ dùng trong một kết quả để nối quan hệ với chủ thể.
`entity_id` để trống cho đến khi PostgreSQL cấp mã mờ. Mã không ghép tên hay năm.
Mỗi từ khóa có giá trị, mỗi danh xưng, mỗi số đo và mỗi quan hệ kèm câu trích
và vị trí ký tự. `end` là chỉ số sau ký tự cuối. Độ dài `quote` bằng `end - start`.
Sai danh mục, sai cặp đầu-đuôi, hoặc thiếu `role` của `FAMILY_RELATION` thì từ chối.
"""
from __future__ import annotations

import re
from datetime import date
from decimal import Decimal
from typing import Annotated, Generic, Literal, TypeVar, Union

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from schema.catalogs import (
    ENTITY_ID_PREFIX,
    ENTITY_ID_WIDTH,
    OFFICE_RELATIONS,
    RELATION_PAIRS,
    ArtifactType,
    ConceptCategory,
    EntityType,
    EventType,
    FamilyRole,
    GroupType,
    HistoricalRole,
    PlaceRole,
    RelationType,
    SourcePerspective,
    SpatialCategory,
    TemporalGranularity,
    VerificationStatus,
)

T = TypeVar("T")
STRICT = ConfigDict(extra="forbid")
LunarDay = Annotated[int, Field(ge=1, le=30)]
LunarMonth = Annotated[int, Field(ge=1, le=12)]
EraYear = Annotated[int, Field(ge=1)]


class Span(BaseModel):
    model_config = STRICT
    quote: str = Field(min_length=1)
    start: int = Field(ge=0)
    end: int = Field(ge=0)

    @model_validator(mode="after")
    def span_matches_quote(self) -> "Span":
        if self.end <= self.start:
            raise ValueError("end phải lớn hơn start")
        if self.end - self.start != len(self.quote):
            raise ValueError("độ dài quote phải bằng end - start")
        return self


class Cited(Span, Generic[T]):
    value: T

    @model_validator(mode="after")
    def value_not_blank(self) -> "Cited":
        if isinstance(self.value, str) and not self.value.strip():
            raise ValueError("value không được rỗng")
        return self


class Alias(Span):
    alias_name: str = Field(min_length=1)
    alias_type: str = Field(min_length=1)


class Measurement(Span):
    raw_expression: str = Field(min_length=1)
    quantity_raw: Decimal | None = None
    unit_raw: str | None = None
    target_type: str | None = None
    normalized_value_si: Decimal | None = None
    si_unit: str | None = None
    conversion_note: str | None = None

    @model_validator(mode="after")
    def si_pair(self) -> "Measurement":
        has_value = self.normalized_value_si is not None
        has_unit = bool(self.si_unit)
        if has_value != has_unit:
            raise ValueError("normalized_value_si và si_unit phải cùng có hoặc cùng trống")
        for label, text in (
            ("unit_raw", self.unit_raw),
            ("target_type", self.target_type),
            ("si_unit", self.si_unit),
            ("conversion_note", self.conversion_note),
        ):
            if text is not None and not text.strip():
                raise ValueError("%s không được là chuỗi rỗng" % label)
        return self


class EntityBase(BaseModel):
    model_config = STRICT
    local_id: str = Field(min_length=1, pattern=r"^\S+$")
    entity_id: str | None = None
    canonical_name: Cited[str]
    wikidata_id: str | None = Field(default=None, max_length=32)
    verification_status: VerificationStatus = VerificationStatus.DRAFT
    confidence_score: Decimal | None = Field(default=None, ge=0, le=Decimal("9.999"))
    aliases: list[Alias] = Field(default_factory=list)
    measurements: list[Measurement] = Field(default_factory=list)

    @model_validator(mode="after")
    def entity_id_matches_type(self) -> "EntityBase":
        if self.entity_id is None:
            return self
        prefix = ENTITY_ID_PREFIX[self.entity_type]
        width = ENTITY_ID_WIDTH[self.entity_type]
        pattern = re.escape(prefix) + r"\d{" + str(width) + r"}"
        if re.fullmatch(pattern, self.entity_id) is None:
            raise ValueError("entity_id không đúng mẫu mã mờ của %s" % self.entity_type)
        return self


class PersonEntity(EntityBase):
    entity_type: Literal[EntityType.PERSON] = EntityType.PERSON
    historical_role_class: Cited[HistoricalRole] | None = None
    birth_year: Cited[int] | None = None
    death_year: Cited[int] | None = None


class GroupEntity(EntityBase):
    entity_type: Literal[EntityType.GROUP] = EntityType.GROUP
    group_type: Cited[GroupType] | None = None


class EventEntity(EntityBase):
    entity_type: Literal[EntityType.EVENT] = EntityType.EVENT
    event_type: Cited[EventType] | None = None


class PlaceEntity(EntityBase):
    entity_type: Literal[EntityType.PLACE] = EntityType.PLACE
    spatial_category: Cited[SpatialCategory] | None = None
    modern_name: Cited[str] | None = None


class TimeSpanEntity(EntityBase):
    entity_type: Literal[EntityType.TIMESPAN] = EntityType.TIMESPAN
    temporal_granularity: Cited[TemporalGranularity] | None = None
    raw_text: Cited[str] | None = None
    lunar_day: Cited[LunarDay] | None = None
    lunar_month: Cited[LunarMonth] | None = None
    lunar_year_ganzhi: Cited[str] | None = None
    era_id: Cited[str] | None = None
    era_year: Cited[EraYear] | None = None
    solar_year_start: Cited[int] | None = None
    solar_year_end: Cited[int] | None = None
    solar_date_iso_start: Cited[date] | None = None
    solar_date_iso_end: Cited[date] | None = None

    @model_validator(mode="after")
    def era_id_is_catalog_key(self) -> "TimeSpanEntity":
        if self.era_id is not None and re.fullmatch(r"ERA\d{4}", self.era_id.value) is None:
            raise ValueError("era_id phải là khóa danh mục ERA và bốn số")
        return self


class ArtifactEntity(EntityBase):
    entity_type: Literal[EntityType.ARTIFACT] = EntityType.ARTIFACT
    artifact_type: Cited[ArtifactType] | None = None


class ConceptEntity(EntityBase):
    entity_type: Literal[EntityType.CONCEPT] = EntityType.CONCEPT
    concept_category: Cited[ConceptCategory] | None = None


class SourceEntity(EntityBase):
    entity_type: Literal[EntityType.SOURCE] = EntityType.SOURCE
    source_perspective: Cited[SourcePerspective] | None = None


Entity = Annotated[
    Union[
        PersonEntity,
        GroupEntity,
        EventEntity,
        PlaceEntity,
        TimeSpanEntity,
        ArtifactEntity,
        ConceptEntity,
        SourceEntity,
    ],
    Field(discriminator="entity_type"),
]


class Relation(Span):
    head_local_id: str = Field(min_length=1, pattern=r"^\S+$")
    relation_type: RelationType
    tail_local_id: str = Field(min_length=1, pattern=r"^\S+$")
    role: FamilyRole | None = None
    place_role: PlaceRole | None = None
    title: str | None = None
    official_rank: str | None = None

    @model_validator(mode="after")
    def role_and_office(self) -> "Relation":
        if self.relation_type == RelationType.FAMILY_RELATION:
            if self.role is None:
                raise ValueError(
                    "FAMILY_RELATION cần role là FATHER, MOTHER, CHILD, SPOUSE hoặc SIBLING"
                )
        elif self.role is not None:
            raise ValueError("role chỉ dùng cho FAMILY_RELATION")
        if self.relation_type == RelationType.RESIDED_AT:
            if self.place_role is None:
                raise ValueError(
                    "RESIDED_AT cần place_role là RESIDENCE, FIEF, HOMETOWN, BIRTHPLACE, DEATHPLACE hoặc BURIAL"
                )
        elif self.place_role is not None:
            raise ValueError("place_role chỉ dùng cho RESIDED_AT")
        has_office = bool(self.title or self.official_rank)
        if self.relation_type.value in OFFICE_RELATIONS:
            if self.title is not None and not self.title.strip():
                raise ValueError("title không được là chuỗi rỗng")
            if self.official_rank is not None and not self.official_rank.strip():
                raise ValueError("official_rank không được là chuỗi rỗng")
        elif has_office:
            raise ValueError("title và official_rank chỉ dùng cho SERVED_IN và GOVERNED")
        return self


class ExtractionResult(BaseModel):
    model_config = STRICT
    entities: list[Entity]
    relations: list[Relation]

    @model_validator(mode="after")
    def pairs_and_ids(self) -> "ExtractionResult":
        types_by_local: dict[str, str] = {}
        for entity in self.entities:
            if entity.local_id in types_by_local:
                raise ValueError("local_id bị lặp: %s" % entity.local_id)
            types_by_local[entity.local_id] = entity.entity_type.value
        seen_triples: set[tuple[str, str, str]] = set()
        for relation in self.relations:
            head_type = types_by_local.get(relation.head_local_id)
            tail_type = types_by_local.get(relation.tail_local_id)
            if head_type is None:
                raise ValueError(
                    "head_local_id không có trong danh sách chủ thể: %s" % relation.head_local_id
                )
            if tail_type is None:
                raise ValueError(
                    "tail_local_id không có trong danh sách chủ thể: %s" % relation.tail_local_id
                )
            allowed = RELATION_PAIRS[relation.relation_type.value]
            if (head_type, tail_type) not in allowed:
                raise ValueError(
                    "Sai cặp chủ thể cho %s: %s -> %s"
                    % (relation.relation_type.value, head_type, tail_type)
                )
            triple = (
                relation.head_local_id,
                relation.relation_type.value,
                relation.tail_local_id,
            )
            if triple in seen_triples:
                raise ValueError("Cặp đầu, loại, đuôi bị lặp: %s %s %s" % triple)
            seen_triples.add(triple)
        return self


def parse_extraction(payload: dict) -> ExtractionResult:
    """Đọc một dict JSON. Sai schema thì ném ValidationError, không sửa dữ liệu."""
    return ExtractionResult.model_validate(payload)


__all__ = [
    "Alias",
    "ArtifactEntity",
    "Cited",
    "ConceptEntity",
    "Entity",
    "EventEntity",
    "ExtractionResult",
    "GroupEntity",
    "Measurement",
    "PersonEntity",
    "PlaceEntity",
    "Relation",
    "SourceEntity",
    "Span",
    "TimeSpanEntity",
    "ValidationError",
    "parse_extraction",
]
