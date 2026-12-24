# -*- coding: utf-8 -*-
"""Danh mục đóng dùng chung cho schema Pydantic và bước nạp."""
from __future__ import annotations

from enum import Enum


class EntityType(str, Enum):
    PERSON = "Person"
    GROUP = "Group"
    EVENT = "Event"
    PLACE = "Place"
    TIMESPAN = "TimeSpan"
    ARTIFACT = "Artifact"
    CONCEPT = "Concept"
    SOURCE = "Source"


class VerificationStatus(str, Enum):
    DRAFT = "DRAFT"
    VERIFIED = "VERIFIED"
    FLAGGED = "FLAGGED"


class HistoricalRole(str, Enum):
    MONARCH = "Monarch"
    MILITARY_COMMANDER = "MilitaryCommander"
    SCHOLAR_OFFICIAL = "ScholarOfficial"
    RELIGIOUS_FIGURE = "ReligiousFigure"
    CULTURAL_CREATOR = "CulturalCreator"
    CIVILIAN_WITNESS = "CivilianWitness"
    DIPLOMAT = "Diplomat"


class GroupType(str, Enum):
    DYNASTY = "Dynasty"
    IMPERIAL_COURT = "ImperialCourt"
    MILITARY_FORCE = "MilitaryForce"
    SOCIAL_CLASS = "SocialClass"
    RELIGIOUS_SECT = "ReligiousSect"
    INTERNATIONAL_ORG = "InternationalOrg"
    REBEL_FACTION = "RebelFaction"


class EventType(str, Enum):
    MILITARY_BATTLE = "MilitaryBattle"
    POLITICAL_REFORM = "PoliticalReform"
    DIPLOMACY = "Diplomacy"
    CULTURAL_RELIGIOUS = "CulturalReligious"
    UPRISING_REBELLION = "UprisingRebellion"
    PERSONAL_MILESTONE = "PersonalMilestone"
    SOCIO_ECONOMIC_EVENT = "SocioEconomicEvent"


class SpatialCategory(str, Enum):
    ADMINISTRATIVE_CENTER = "AdministrativeCenter"
    BATTLEFIELD = "Battlefield"
    STRATEGIC_PASS = "StrategicPass"
    WATERWAY_PORT = "WaterwayPort"
    CULTURAL_SITE = "CulturalSite"
    NATURAL_LANDMARK = "NaturalLandmark"


class TemporalGranularity(str, Enum):
    EXACT_DAY = "ExactDay"
    MONTH_YEAR = "MonthYear"
    SPECIFIC_YEAR = "SpecificYear"
    REGNAL_ERA = "RegnalEra"
    DYNASTIC_PERIOD = "DynasticPeriod"
    CENTURY = "Century"


class ArtifactType(str, Enum):
    WEAPON_EQUIPMENT = "WeaponEquipment"
    LITERARY_WORK = "LiteraryWork"
    EPIGRAPHY = "Epigraphy"
    MONUMENT_ARCHITECTURE = "MonumentArchitecture"
    SACRED_RELIC = "SacredRelic"
    HISTORICAL_DOCUMENT = "HistoricalDocument"


class ConceptCategory(str, Enum):
    MILITARY_TACTIC = "MilitaryTactic"
    GRAND_STRATEGY = "GrandStrategy"
    GOVERNANCE_PHILOSOPHY = "GovernancePhilosophy"
    IDEOLOGICAL_DOCTRINE = "IdeologicalDoctrine"
    DIPLOMATIC_PRINCIPLE = "DiplomaticPrinciple"


class SourcePerspective(str, Enum):
    DOMESTIC_OFFICIAL = "DomesticOfficial"
    FOREIGN_HOSTILE = "ForeignHostile"
    PRIVATE_SCHOLARLY = "PrivateScholarly"
    ARCHAEOLOGICAL = "Archaeological"
    FOLK_TRADITION = "FolkTradition"


class FamilyRole(str, Enum):
    FATHER = "FATHER"
    MOTHER = "MOTHER"
    CHILD = "CHILD"
    SPOUSE = "SPOUSE"
    SIBLING = "SIBLING"


class PlaceRole(str, Enum):
    RESIDENCE = "RESIDENCE"
    FIEF = "FIEF"
    HOMETOWN = "HOMETOWN"
    BIRTHPLACE = "BIRTHPLACE"
    DEATHPLACE = "DEATHPLACE"
    BURIAL = "BURIAL"


class RelationType(str, Enum):
    FAMILY_RELATION = "FAMILY_RELATION"
    TEACHER_OF = "TEACHER_OF"
    ALLIED_WITH = "ALLIED_WITH"
    RIVAL_OF = "RIVAL_OF"
    RULED = "RULED"
    SERVED_IN = "SERVED_IN"
    FOUNDED = "FOUNDED"
    REBELLED_AGAINST = "REBELLED_AGAINST"
    AUTHORED = "AUTHORED"
    COMMEMORATED = "COMMEMORATED"
    CAUSED = "CAUSED"
    PRECEDED = "PRECEDED"
    SUB_EVENT_OF = "SUB_EVENT_OF"
    COMMANDED = "COMMANDED"
    PARTICIPATED_IN = "PARTICIPATED_IN"
    OPPOSED_IN = "OPPOSED_IN"
    TOOK_PLACE_AT = "TOOK_PLACE_AT"
    OCCURRED_DURING = "OCCURRED_DURING"
    EMPLOYED_STRATEGY = "EMPLOYED_STRATEGY"
    LEFT_HERITAGE = "LEFT_HERITAGE"
    SUPPORTS = "SUPPORTS"
    LOCATED_IN = "LOCATED_IN"
    CAPITAL_OF = "CAPITAL_OF"
    INFLUENCED_BY = "INFLUENCED_BY"
    RESIDED_AT = "RESIDED_AT"
    SUCCEEDED = "SUCCEEDED"
    MEMBER_OF = "MEMBER_OF"
    GOVERNED = "GOVERNED"


FAMILY_ROLES = frozenset(role.value for role in FamilyRole)
PLACE_ROLES = frozenset(role.value for role in PlaceRole)
OFFICE_RELATIONS = frozenset({"SERVED_IN", "GOVERNED"})

RELATION_PAIRS = {
    RelationType.FAMILY_RELATION.value: frozenset({("Person", "Person")}),
    RelationType.TEACHER_OF.value: frozenset({("Person", "Person")}),
    RelationType.ALLIED_WITH.value: frozenset({("Person", "Person")}),
    RelationType.RIVAL_OF.value: frozenset({("Person", "Person")}),
    RelationType.RULED.value: frozenset({("Person", "Group")}),
    RelationType.SERVED_IN.value: frozenset({("Person", "Group")}),
    RelationType.FOUNDED.value: frozenset({("Person", "Group")}),
    RelationType.REBELLED_AGAINST.value: frozenset({("Person", "Group")}),
    RelationType.AUTHORED.value: frozenset({("Person", "Artifact"), ("Group", "Artifact")}),
    RelationType.COMMEMORATED.value: frozenset({("Artifact", "Person"), ("Artifact", "Event")}),
    RelationType.CAUSED.value: frozenset({("Event", "Event")}),
    RelationType.PRECEDED.value: frozenset({("Event", "Event")}),
    RelationType.SUB_EVENT_OF.value: frozenset({("Event", "Event")}),
    RelationType.COMMANDED.value: frozenset({("Person", "Event")}),
    RelationType.PARTICIPATED_IN.value: frozenset({("Person", "Event")}),
    RelationType.OPPOSED_IN.value: frozenset({("Person", "Event"), ("Group", "Event")}),
    RelationType.TOOK_PLACE_AT.value: frozenset({("Event", "Place")}),
    RelationType.OCCURRED_DURING.value: frozenset({("Event", "TimeSpan")}),
    RelationType.EMPLOYED_STRATEGY.value: frozenset({("Event", "Concept")}),
    RelationType.LEFT_HERITAGE.value: frozenset({("Event", "Artifact")}),
    RelationType.SUPPORTS.value: frozenset({("Source", "Event")}),
    RelationType.LOCATED_IN.value: frozenset({("Place", "Place")}),
    RelationType.CAPITAL_OF.value: frozenset({("Place", "Group")}),
    RelationType.INFLUENCED_BY.value: frozenset({
        ("Concept", "Concept"),
        ("Group", "Concept"),
        ("Event", "Concept"),
    }),
    RelationType.RESIDED_AT.value: frozenset({("Person", "Place")}),
    RelationType.SUCCEEDED.value: frozenset({("Person", "Person")}),
    RelationType.MEMBER_OF.value: frozenset({("Person", "Group")}),
    RelationType.GOVERNED.value: frozenset({("Person", "Place")}),
}

ENTITY_ID_WIDTH = {
    "Person": 5,
    "Event": 5,
    "Group": 4,
    "Place": 4,
    "TimeSpan": 4,
    "Artifact": 4,
    "Concept": 4,
    "Source": 4,
}

ENTITY_ID_PREFIX = {
    "Person": "P",
    "Event": "EV",
    "Group": "GRP",
    "Place": "LOC",
    "TimeSpan": "TIM",
    "Artifact": "ART",
    "Concept": "CON",
    "Source": "SRC",
}

PREFIX = {
    "Person": ("seq_person", "P"),
    "Event": ("seq_event", "EV"),
    "Group": ("seq_group", "GRP"),
    "Place": ("seq_place", "LOC"),
    "TimeSpan": ("seq_time", "TIM"),
    "Artifact": ("seq_artifact", "ART"),
    "Concept": ("seq_concept", "CON"),
    "Source": ("seq_source", "SRC"),
}

COMMON_FIELDS = (
    "entity_id",
    "entity_type",
    "canonical_name",
    "wikidata_id",
    "verification_status",
    "confidence_score",
)

TYPE_TABLES = {
    "Person": (
        "entity_persons",
        ("historical_role_class", "birth_year", "death_year"),
    ),
    "Group": ("entity_groups", ("group_type",)),
    "Event": ("entity_events", ("event_type",)),
    "Place": ("entity_places", ("spatial_category", "modern_name")),
    "TimeSpan": (
        "entity_timespans",
        (
            "temporal_granularity",
            "raw_text",
            "lunar_day",
            "lunar_month",
            "lunar_year_ganzhi",
            "era_id",
            "era_year",
            "solar_year_start",
            "solar_year_end",
            "solar_date_iso_start",
            "solar_date_iso_end",
        ),
    ),
    "Artifact": ("entity_artifacts", ("artifact_type",)),
    "Concept": ("entity_concepts", ("concept_category",)),
    "Source": ("entity_sources", ("source_perspective",)),
}

NODE_PROPS = (
    "canonical_name",
    "verification_status",
    "historical_role_class",
    "group_type",
    "event_type",
    "spatial_category",
    "modern_name",
    "temporal_granularity",
    "artifact_type",
    "concept_category",
    "source_perspective",
    "raw_text",
    "lunar_year_ganzhi",
    "era_year",
    "solar_year_start",
    "solar_year_end",
    "birth_year",
    "death_year",
)


def check_relation(
    relation_type: str,
    head_type: str,
    tail_type: str,
    role: str | None = None,
    place_role: str | None = None,
) -> None:
    allowed = RELATION_PAIRS.get(relation_type)
    if allowed is None:
        raise ValueError("Loại quan hệ không có trong schema: %s" % relation_type)
    if (head_type, tail_type) not in allowed:
        raise ValueError("Sai cặp chủ thể cho %s: %s -> %s" % (relation_type, head_type, tail_type))
    if relation_type == "FAMILY_RELATION" and role not in FAMILY_ROLES:
        raise ValueError("FAMILY_RELATION cần role là FATHER, MOTHER, CHILD, SPOUSE hoặc SIBLING")
    if relation_type == "RESIDED_AT" and place_role not in PLACE_ROLES:
        raise ValueError(
            "RESIDED_AT cần place_role là RESIDENCE, FIEF, HOMETOWN, BIRTHPLACE, DEATHPLACE hoặc BURIAL"
        )
