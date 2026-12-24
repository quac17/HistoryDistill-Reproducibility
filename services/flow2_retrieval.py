# -*- coding: utf-8 -*-
"""Luồng 2 (F2_ver1): Động cơ Truy xuất Lai Đồ thị Tri thức & Xếp hạng Thẩm quyền Sử liệu Hai trục.

Kiến trúc 5 tầng (0 token LLM ở lõi truy xuất, độ trễ < 50 ms):
1. Query Parser 0-LLM (pipeline/query_parser.py)
2. Query Entity Linker 4 nấc + 4 luật Veto G5 + Dị bản kỵ húy (Tông <-> Tôn) + Soft Did-You-Mean
3. Hybrid Graph (1-2 hop + Edge Provenance + Graph Intersection + Hub Dampening) + Dual-Form BM25 -> RRF (k=60)
4. Dual-Axis V2 Source Reranking (STUDENT_EXAM_PREP / INQUIRY_LEARNING / ACADEMIC_RESEARCH / BALANCED) + Source Diversification
5. Cross-Source Corroboration Flags (CORROBORATED_MULTI_SOURCE / FOLK_ONLY_WARNING / TEMPORAL_DIVERGENCE_NOTE)

Hỗ trợ Dual-Backend:
- PortableKnowledgeStore: nạp trực tiếp đầu ra Flow 1 JSONL/JSON (chạy không cần Docker & trên Google Colab)
- PostgresNeo4jStore: đọc từ PostgreSQL Master Registry + Neo4j (Production Docker)
"""
from __future__ import annotations

import json
import math
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from pipeline.query_parser import (
    ParsedQuery,
    VI_STOPWORDS,
    generate_taboo_variants,
    is_taboo_tontong_pair,
    norm_accented_text,
    parse_query,
    unaccent_text,
)
from services.resolve_service import (
    AMBIGUOUS_TITLES,
    jaro_winkler,
    normalize_surface,
)

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_KB_PATH = ROOT_DIR / "data" / "gold" / "resolve" / "kb_entities.json"
DEFAULT_SEED_200_PATH = ROOT_DIR / "data" / "benchmark_600_incremental" / "01_seed_db" / "seed_200_verified.jsonl"
DEFAULT_F1_VER3_RECORDS_PATH = ROOT_DIR / "data" / "eval" / "flow1_history" / "F1_ver3" / "F1_ver3_100chunks_records.json"

FLOW2_VERSION = "F2_ver3"

_VI_HISTORICAL_SURNAMES: frozenset[str] = frozenset({
    "tran", "ly", "le", "nguyen", "ngo", "dinh", "ho", "pham",
    "do", "truong", "hoang", "mac", "to", "vu", "bui", "duong", "phan",
})

_DYNASTY_SURNAME_MAP: dict[str, str] = {
    "tien ly": "ly",
    "nha tien ly": "ly",
    "nha ngo": "ngo",
    "thoi ngo": "ngo",
    "nha dinh": "dinh",
    "thoi dinh": "dinh",
    "tien le": "le",
    "nha tien le": "le",
    "nha ly": "ly",
    "thoi ly": "ly",
    "trieu ly": "ly",
    "nha tran": "tran",
    "thoi tran": "tran",
    "trieu tran": "tran",
    "nha ho": "ho",
    "thoi ho": "ho",
    "nha hau le": "le",
    "le so": "le",
    "nha le so": "le",
    "thoi le so": "le",
    "trieu le so": "le",
    "nha le": "le",
    "nha mac": "mac",
    "nha nguyen": "nguyen",
    "thoi nguyen": "nguyen",
}

_ROYAL_DYNASTY_SURNAMES: frozenset[str] = frozenset({"ly", "tran", "le", "ngo", "dinh", "ho", "mac", "nguyen"})

# Chế độ xếp hạng hai trục V2: (w_edu, w_hist) với tổng = 1.0
MODE_WEIGHTS: dict[str, tuple[float, float]] = {
    "STUDENT_EXAM_PREP": (0.75, 0.25),
    "INQUIRY_LEARNING": (0.44, 0.56),
    "ACADEMIC_RESEARCH": (0.125, 0.875),
    "BALANCED": (0.50, 0.50),
}

# Bảng thẩm quyền hai trục V2 cho 12+ đầu sử liệu trong kho 600 chunks
# Khớp trực tiếp Note/he-thong-diem-tin-cay-su-lieu-hai-truc-giao-duc-v2.md & init_source_credibility.json
DUAL_AXIS_SOURCE_CATALOG: dict[str, dict[str, Any]] = {
    "lam son thuc luc": {
        "source_id": "SRC0002",
        "book_title": "Lam Sơn thực lục",
        "author_compiler": "Nguyễn Trãi",
        "tier_label": "Chính sử / Ký sự đương thời",
        "r_hist": 0.90,
        "p_edu": 0.80,
        "a_ref": 1.00,
        "is_folk": False,
        "is_edu_standard": False,
    },
    "dai viet su ky toan thu": {
        "source_id": "SRC0001",
        "book_title": "Đại Việt sử ký toàn thư",
        "author_compiler": "Ngô Sĩ Liên",
        "tier_label": "Chính sử biên niên",
        "r_hist": 0.89,
        "p_edu": 0.75,
        "a_ref": 0.92,
        "is_folk": False,
        "is_edu_standard": False,
    },
    "dai viet su luoc": {
        "source_id": "SRC0006",
        "book_title": "Đại Việt sử lược",
        "author_compiler": "Khuyết danh (TK XIV)",
        "tier_label": "Chính sử biên niên cổ",
        "r_hist": 0.89,
        "p_edu": 0.65,
        "a_ref": 0.92,
        "is_folk": False,
        "is_edu_standard": False,
    },
    "kham dinh viet su thong giam cuong muc": {
        "source_id": "SRC0007",
        "book_title": "Khâm định Việt sử thông giám cương mục",
        "author_compiler": "Quốc sử quán triều Nguyễn",
        "tier_label": "Chính sử khảo chứng",
        "r_hist": 0.86,
        "p_edu": 0.65,
        "a_ref": 0.92,
        "is_folk": False,
        "is_edu_standard": False,
    },
    "dai viet thong su": {
        "source_id": "SRC0011",
        "book_title": "Đại Việt thông sử",
        "author_compiler": "Lê Quý Đôn",
        "tier_label": "Chính sử / Sử chí",
        "r_hist": 0.86,
        "p_edu": 0.65,
        "a_ref": 0.85,
        "is_folk": False,
        "is_edu_standard": False,
    },
    "an nam chi luoc": {
        "source_id": "SRC0012",
        "book_title": "An Nam chí lược",
        "author_compiler": "Lê Tắc",
        "tier_label": "Tư liệu ngoại biên đối chứng",
        "r_hist": 0.81,
        "p_edu": 0.50,
        "a_ref": 0.81,
        "is_folk": False,
        "is_edu_standard": False,
    },
    "viet nam su luoc": {
        "source_id": "SRC0003",
        "book_title": "Việt Nam sử lược",
        "author_compiler": "Trần Trọng Kim",
        "tier_label": "Thông sử học giả hiện đại",
        "r_hist": 0.80,
        "p_edu": 0.85,
        "a_ref": 0.65,
        "is_folk": False,
        "is_edu_standard": False,
    },
    "sach giao khoa lich su va dia li 7": {
        "source_id": "SRC0013",
        "book_title": "Sách giáo khoa Lịch sử và Địa lí 7",
        "author_compiler": "Bộ GD&ĐT (GDPT 2018)",
        "tier_label": "Sách giáo khoa chuẩn GDPT 2018",
        "r_hist": 0.90,
        "p_edu": 1.00,
        "a_ref": 0.73,
        "is_folk": False,
        "is_edu_standard": True,
    },
    "sach giao khoa lich su va dia li 8": {
        "source_id": "SRC0014",
        "book_title": "Sách giáo khoa Lịch sử và Địa lí 8",
        "author_compiler": "Bộ GD&ĐT (GDPT 2018)",
        "tier_label": "Sách giáo khoa chuẩn GDPT 2018",
        "r_hist": 0.90,
        "p_edu": 1.00,
        "a_ref": 0.73,
        "is_folk": False,
        "is_edu_standard": True,
    },
    "tai lieu khao thi pho thong gdpt 2018": {
        "source_id": "SRC0015",
        "book_title": "Tài liệu Khảo thí Phổ thông GDPT 2018",
        "author_compiler": "Bộ GD&ĐT / ĐGNL",
        "tier_label": "Định chuẩn khảo thí GDPT 2018",
        "r_hist": 0.92,
        "p_edu": 0.99,
        "a_ref": 0.73,
        "is_folk": False,
        "is_edu_standard": True,
    },
    "viet dien u linh tap": {
        "source_id": "SRC0009",
        "book_title": "Việt điện u linh tập",
        "author_compiler": "Lý Tế Xuyên",
        "tier_label": "Dã sử / Thần tích (cần đối chứng chính sử)",
        "r_hist": 0.57,
        "p_edu": 0.45,
        "a_ref": 0.46,
        "is_folk": True,
        "is_edu_standard": False,
    },
    "linh nam chich quai": {
        "source_id": "SRC0010",
        "book_title": "Lĩnh Nam chích quái",
        "author_compiler": "Trần Thế Pháp",
        "tier_label": "Truyền kỳ / Dã sử (cần đối chứng chính sử)",
        "r_hist": 0.44,
        "p_edu": 0.50,
        "a_ref": 0.27,
        "is_folk": True,
        "is_edu_standard": False,
    },
}

# Các danh từ địa danh loại hình cộc (G4/G5 Place Type-Modifier Veto)
PLACE_TYPE_PREFIXES: tuple[str, ...] = (
    "van mieu", "chua", "den", "lang", "mieu", "thanh", "song", "nui", "cua bien", "cua", "chau", "huyen",
)
# Tiền tố triều đại khu biệt (G5 Dynastic Qualifier Guard)
DYNASTIC_QUALIFIERS: frozenset[str] = frozenset({"tien", "hau", "so", "trung", "bac", "nam", "dong", "tay"})
# Danh xưng quá chung không làm chủ thể khớp tự động trong câu hỏi đa từ
QUERY_GENERIC_SKIP: frozenset[str] = frozenset({
    "vua", "nha vua", "hoang de", "quan", "quan ta", "nguoi", "ho", "nuoc",
    "nuoc ta", "nam", "thang", "ngay", "thoi", "trieu", "nha", "thanh", "song",
    "tran", "cuoc", "tai", "nguon", "sach", "su", "lich su", "chi huy",
})


def lookup_source_meta(source_title: str, a_ref_fallback: float | None = None) -> dict[str, Any]:
    """Ánh xạ tên sách/tài liệu về bản ghi thẩm quyền hai trục V2."""
    u = unaccent_text(source_title)
    if u in DUAL_AXIS_SOURCE_CATALOG:
        return dict(DUAL_AXIS_SOURCE_CATALOG[u])
    if ("sach giao khoa" in u or "sgk" in u) and "7" in u:
        return dict(DUAL_AXIS_SOURCE_CATALOG["sach giao khoa lich su va dia li 7"])
    if ("sach giao khoa" in u or "sgk" in u) and "8" in u:
        return dict(DUAL_AXIS_SOURCE_CATALOG["sach giao khoa lich su va dia li 8"])
    for key, meta in DUAL_AXIS_SOURCE_CATALOG.items():
        if key in u or u in key:
            return dict(meta)
    a_val = float(a_ref_fallback) if a_ref_fallback is not None else 0.70
    return {
        "source_id": f"SRC_EXT_{abs(hash(u)) % 10000:04d}",
        "book_title": source_title or "Sử liệu chưa phân loại",
        "author_compiler": None,
        "tier_label": "Sử liệu tham khảo",
        "r_hist": round(min(0.95, max(0.35, a_val)), 2),
        "p_edu": 0.60,
        "a_ref": round(a_val, 2),
        "is_folk": a_val < 0.50,
        "is_edu_standard": False,
    }


def compute_source_priority(meta: Mapping[str, Any], mode: str = "INQUIRY_LEARNING") -> float:
    """Tính điểm ưu tiên hai trục V2 chuẩn hóa trong [0, 1] theo chế độ truy vấn.

    Giải quyết hiện tượng Pareto-dominance của SGK ở V2:
    - Trong STUDENT_EXAM_PREP & INQUIRY_LEARNING: dùng r_hist = max(r_primary, r_curated) để SGK không bị dìm điểm.
    - Trong ACADEMIC_RESEARCH: chuyển trục sử học sang a_ref (tính nguyên thủy sơ cấp) để chính sử/ký sự đương thời
      (Lam Sơn thực lục, Toàn thư, Cương mục, Đại Việt sử lược) đứng trên SGK khi khảo chứng chuyên sâu.
    """
    m = mode.upper()
    w_edu, w_hist = MODE_WEIGHTS.get(m, MODE_WEIGHTS["INQUIRY_LEARNING"])
    hist_axis = float(meta.get("a_ref", meta.get("r_hist", 0.7))) if m == "ACADEMIC_RESEARCH" else float(meta.get("r_hist", 0.7))
    return round(w_edu * float(meta.get("p_edu", 0.6)) + w_hist * hist_axis, 4)


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def _trigrams(s: str) -> set[str]:
    padded = f"  {s} "
    return {padded[i : i + 3] for i in range(max(1, len(padded) - 2))}


def _trigram_sim(a: str, b: str) -> float:
    ta, tb = _trigrams(a), _trigrams(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def _g5_veto_conflict(query_u: str, cand_u: str, cand_type: str) -> bool:
    """Áp 4 luật Veto cứng từ G4/G5 (Place Modifier, Dynastic Qualifier, Ordinal, Title Subset)."""
    if not query_u or not cand_u or query_u == cand_u:
        return False
    # 1. Place Type-Modifier Conflict ("van mieu bac ninh" != "van mieu quoc tu giam")
    if cand_type in {"Place", "Artifact"}:
        for pref in PLACE_TYPE_PREFIXES:
            p = pref + " "
            if query_u.startswith(p) and cand_u.startswith(p):
                mq = query_u[len(p):].strip()
                mc = cand_u[len(p):].strip()
                if mq and mc and jaro_winkler(mq, mc) < 0.75:
                    return True
    # 2. Dynastic Qualifier & Core-Name Guard ("nha tien ly" != "nha ly", "nha tien ly" != "nha tien le")
    if cand_type == "Group":
        qt = set(query_u.split())
        ct = set(cand_u.split())
        q_qual = qt & DYNASTIC_QUALIFIERS
        c_qual = ct & DYNASTIC_QUALIFIERS
        if q_qual != c_qual:
            return True
        if query_u.startswith(("nha ", "trieu ")) or cand_u.startswith(("nha ", "trieu ")):
            q_core = [t for t in query_u.split() if t not in {"nha", "trieu"} and t not in DYNASTIC_QUALIFIERS]
            c_core = [t for t in cand_u.split() if t not in {"nha", "trieu"} and t not in DYNASTIC_QUALIFIERS]
            if q_core and c_core and q_core != c_core:
                return True
    # 3. Ordinal / Numeral Conflict ("lan 1" != "lan 2", "1258" != "1285")
    q_nums = set(re.findall(r"\b\d+\b", query_u))
    c_nums = set(re.findall(r"\b\d+\b", cand_u))
    if q_nums and c_nums and q_nums != c_nums:
        return True
    # 4. Title Subset Guard ("dai viet su ky" != "dai viet su ky toan thu")
    if cand_type in {"Source", "Artifact"}:
        qt_l, ct_l = query_u.split(), cand_u.split()
        if len(qt_l) != len(ct_l):
            jacc = len(set(qt_l) & set(ct_l)) / max(1, len(set(qt_l) | set(ct_l)))
            if jacc < 0.78:
                return True
    return False


@dataclass
class KBEntityRecord:
    entity_id: str
    entity_type: str
    canonical_name: str
    aliases: list[str] = field(default_factory=list)
    active_start_year: int | None = None
    active_end_year: int | None = None
    chunk_ids: set[str] = field(default_factory=set)
    taboo_aliases_unaccent: set[str] = field(default_factory=set)


@dataclass
class KBRelationEdge:
    head_id: str
    relation_type: str
    tail_id: str
    quote: str
    chunk_ids: set[str] = field(default_factory=set)
    role: str | None = None
    place_role: str | None = None


@dataclass
class KBChunkRecord:
    chunk_id: str
    text: str
    source_id: str
    source_meta: dict[str, Any]
    citation: dict[str, Any]
    context_year: int | None
    entity_ids: set[str] = field(default_factory=set)
    tokens_unaccent: list[str] = field(default_factory=list)
    tokens_accented: list[str] = field(default_factory=list)
    norm_unaccent: str = ""
    norm_accented: str = ""


class PortableKnowledgeStore:
    """Kho tri thức & đồ thị gọn nhẹ trong RAM, nạp trực tiếp từ đầu ra Flow 1 JSONL/JSON + static KB."""

    def __init__(self) -> None:
        self.entities: dict[str, KBEntityRecord] = {}
        self.chunks: dict[str, KBChunkRecord] = {}
        self.edges: list[KBRelationEdge] = []
        self.adj: dict[str, list[tuple[KBRelationEdge, str]]] = defaultdict(list)  # eid -> [(edge, neighbor_id)]

        # Chỉ mục tra cứu nhanh cho Query Entity Linking
        self._by_type_norm: dict[tuple[str, str], str] = {}
        self.exact_accented_idx: dict[str, list[str]] = defaultdict(list)
        self.exact_unaccent_idx: dict[str, list[str]] = defaultdict(list)
        self.alias_entries: list[tuple[str, str, str, str]] = []  # (norm_u, raw_alias, entity_id, entity_type)

        # Chỉ mục BM25 (cả không dấu lẫn có dấu)
        self._bm25_df_u: Counter[str] = Counter()
        self._bm25_df_a: Counter[str] = Counter()
        self._bm25_tf_u: dict[str, Counter[str]] = {}
        self._bm25_tf_a: dict[str, Counter[str]] = {}
        self._avgdl_u: float = 1.0
        self._avgdl_a: float = 1.0
        self._next_eid: int = 1
        self._edge_map: dict[tuple[str, str, str], KBRelationEdge] = {}

    def _upsert_entity(
        self,
        etype: str,
        cname: str,
        *,
        entity_id: str | None = None,
        aliases: Sequence[str] = (),
        start_year: int | None = None,
        end_year: int | None = None,
        is_static_kb: bool = False,
    ) -> KBEntityRecord:
        norm = unaccent_text(cname)
        # Với Event có năm ngay trong tên ("Trận Bạch Đằng năm 1288"), ưu tiên năm tự thân thay vì context_year chunk
        own_years = [int(y) for y in re.findall(r"\b(9\d{2}|1[0-9]{3})\b", norm)]
        if etype == "Event" and own_years and not is_static_kb:
            start_year = min(own_years)
            end_year = max(own_years)

        key = (etype, norm)
        ex_id = self._by_type_norm.get(key)
        if ex_id is None and entity_id and entity_id in self.entities:
            ex_id = entity_id
        # Kiểm tra khớp alias không mơ hồ (kể cả biến thể có/không từ "năm" trước năm dương lịch)
        norm_no_nam = re.sub(r"\bnam\s+(9\d{2}|1[0-9]{3})\b", r"\1", norm)
        if ex_id is None and norm and norm not in AMBIGUOUS_TITLES and norm not in QUERY_GENERIC_SKIP:
            cand_pool = list(self.exact_unaccent_idx.get(norm, ()))
            if norm_no_nam != norm:
                cand_pool.extend(self.exact_unaccent_idx.get(norm_no_nam, ()))
            for cand_id in dict.fromkeys(cand_pool):
                cand = self.entities.get(cand_id)
                if cand and cand.entity_type == etype:
                    # Chỉ gộp nếu không xung đột niên đại (> 80 năm)
                    if (
                        start_year is not None
                        and cand.active_start_year is not None
                        and cand.active_end_year is not None
                        and (start_year < cand.active_start_year - 80 or start_year > cand.active_end_year + 80)
                    ):
                        continue
                    ex_id = cand_id
                    break

        if ex_id is not None:
            rec = self.entities[ex_id]
        else:
            eid = entity_id or f"F2_{etype[:3].upper()}_{self._next_eid:05d}"
            self._next_eid += 1
            rec = KBEntityRecord(
                entity_id=eid,
                entity_type=etype,
                canonical_name=cname,
                aliases=[cname],
                active_start_year=start_year,
                active_end_year=end_year,
            )
            self.entities[eid] = rec
            self._by_type_norm[key] = eid

        # Không ghi đè niên đại chuẩn của static KB bằng context_year của chunk nhắc hồi cố
        is_curated_static = not rec.entity_id.startswith("F2_")
        if is_static_kb or not is_curated_static or rec.active_start_year is None:
            if start_year is not None:
                if rec.active_start_year is None or start_year < rec.active_start_year:
                    rec.active_start_year = start_year
                if rec.active_end_year is None or start_year > rec.active_end_year:
                    rec.active_end_year = start_year
            if end_year is not None:
                if rec.active_end_year is None or end_year > rec.active_end_year:
                    rec.active_end_year = end_year

        existing_a_u = {unaccent_text(a) for a in rec.aliases}
        for al in [cname, *aliases]:
            al_s = str(al or "").strip()
            if not al_s:
                continue
            al_u = unaccent_text(al_s)
            if al_u and al_u not in existing_a_u:
                rec.aliases.append(al_s)
                existing_a_u.add(al_u)
            for tv in generate_taboo_variants(al_s):
                tv_u = unaccent_text(tv)
                if tv_u and tv_u not in existing_a_u:
                    rec.aliases.append(tv)
                    existing_a_u.add(tv_u)
                    if is_taboo_tontong_pair(al_s, tv):
                        rec.taboo_aliases_unaccent.add(tv_u)
        return rec

    def load_static_kb(self, kb_path: Path = DEFAULT_KB_PATH) -> int:
        if not kb_path.exists():
            return 0
        raw = json.loads(kb_path.read_text(encoding="utf-8"))
        rows = raw.get("entities", raw) if isinstance(raw, dict) else raw
        cnt = 0
        for row in rows:
            etype = str(row.get("entity_type") or "")
            cname = str(row.get("canonical_name") or "").strip()
            if not etype or not cname:
                continue
            raw_aliases = list(row.get("aliases") or [])
            # Tự động sinh biến thể "năm YYYY" cho các sự kiện có "(YYYY)" trong static KB
            for cand_name in [cname, *raw_aliases]:
                ym = re.search(r"\((\d{3,4})\)", str(cand_name))
                if ym:
                    yr_s = ym.group(1)
                    base_n = re.sub(r"\s*\(\d{3,4}\)", "", str(cand_name)).strip()
                    if base_n:
                        raw_aliases.append(f"{base_n} {yr_s}")
                        raw_aliases.append(f"{base_n} năm {yr_s}")
            rec = self._upsert_entity(
                etype,
                cname,
                entity_id=str(row.get("entity_id") or "") or None,
                aliases=raw_aliases,
                start_year=row.get("active_start_year"),
                end_year=row.get("active_end_year"),
                is_static_kb=True,
            )
            # Đăng ký sớm alias vào exact_unaccent_idx để chunk ingest tự gộp alias về đúng mã mờ!
            for al in rec.aliases:
                au = unaccent_text(al)
                if au and rec.entity_id not in self.exact_unaccent_idx[au]:
                    self.exact_unaccent_idx[au].append(rec.entity_id)
            cnt += 1
        return cnt

    def add_chunk_record(
        self,
        *,
        chunk_id: str,
        text: str,
        source_title: str,
        entities: Sequence[Mapping[str, Any]],
        relations: Sequence[Mapping[str, Any]],
        citation: Mapping[str, Any] | None = None,
        a_ref: float | None = None,
        context_year: int | None = None,
    ) -> None:
        if chunk_id in self.chunks:
            return
        if context_year is None:
            m = re.search(r"\b(9\d{2}|1[0-9]{3})\b", text)
            context_year = int(m.group(1)) if m else None
        smeta = lookup_source_meta(source_title, a_ref_fallback=a_ref)
        u_txt = unaccent_text(text)
        a_txt = norm_accented_text(text)
        toks_u = [t for t in u_txt.split() if len(t) >= 2 and t not in VI_STOPWORDS]
        toks_a = [t for t in a_txt.split() if len(t) >= 2 and unaccent_text(t) not in VI_STOPWORDS]

        chunk_rec = KBChunkRecord(
            chunk_id=chunk_id,
            text=text,
            source_id=smeta["source_id"],
            source_meta=smeta,
            citation=dict(citation or {"book_title": smeta["book_title"]}),
            context_year=context_year,
            tokens_unaccent=toks_u,
            tokens_accented=toks_a,
            norm_unaccent=u_txt,
            norm_accented=a_txt,
        )
        self.chunks[chunk_id] = chunk_rec

        lid_to_eid: dict[str, str] = {}
        for e in entities:
            cname = str(e.get("canonical_name") or "").strip()
            etype = str(e.get("entity_type") or "").strip()
            if not cname or not etype:
                continue
            ent_rec = self._upsert_entity(etype, cname, start_year=context_year, end_year=context_year)
            ent_rec.chunk_ids.add(chunk_id)
            chunk_rec.entity_ids.add(ent_rec.entity_id)
            if e.get("local_id"):
                lid_to_eid[str(e["local_id"])] = ent_rec.entity_id

        for r in relations:
            hid = lid_to_eid.get(str(r.get("head_local_id") or ""))
            tid = lid_to_eid.get(str(r.get("tail_local_id") or ""))
            rtype = str(r.get("relation_type") or "").strip()
            if not hid or not tid or not rtype or hid == tid:
                continue
            ekey = (hid, rtype, tid)
            edge = self._edge_map.get(ekey)
            if edge is None:
                edge = KBRelationEdge(
                    head_id=hid,
                    relation_type=rtype,
                    tail_id=tid,
                    quote=str(r.get("quote") or "")[:200],
                    role=r.get("role"),
                    place_role=r.get("place_role"),
                )
                self._edge_map[ekey] = edge
                self.edges.append(edge)
                self.adj[hid].append((edge, tid))
                self.adj[tid].append((edge, hid))
            edge.chunk_ids.add(chunk_id)

    def _coalesce_given_name_aliases(self) -> int:
        """Gộp thực thể Person dạng tỉnh lược họ 2 từ (vd 'Thủ Độ') vào bản đầy đủ duy nhất ('Trần Thủ Độ')."""
        full_by_suffix: dict[str, list[KBEntityRecord]] = defaultdict(list)
        for rec in self.entities.values():
            if rec.entity_type != "Person" or not rec.chunk_ids:
                continue
            toks = unaccent_text(rec.canonical_name).split()
            if len(toks) == 3 and toks[0] in _VI_HISTORICAL_SURNAMES:
                suf = f"{toks[1]} {toks[2]}"
                if suf not in AMBIGUOUS_TITLES and suf not in QUERY_GENERIC_SKIP:
                    full_by_suffix[suf].append(rec)

        merged = 0
        for rec in list(self.entities.values()):
            if rec.entity_type != "Person" or not rec.chunk_ids or not rec.entity_id.startswith("F2_"):
                continue
            ru = unaccent_text(rec.canonical_name)
            if len(ru.split()) != 2 or ru in AMBIGUOUS_TITLES or ru in QUERY_GENERIC_SKIP:
                continue
            cands = full_by_suffix.get(ru, [])
            if len(cands) != 1:
                continue
            target = cands[0]
            if target.entity_id == rec.entity_id:
                continue
            # Kiểm tra tương thích niên đại (nếu cả 2 đều có năm)
            if (
                rec.active_start_year is not None
                and target.active_start_year is not None
                and target.active_end_year is not None
                and (rec.active_end_year or rec.active_start_year) < target.active_start_year - 60
            ):
                continue
            if (
                rec.active_start_year is not None
                and target.active_end_year is not None
                and rec.active_start_year > target.active_end_year + 60
            ):
                continue
            # Gộp chunk_ids, aliases và ánh xạ đồ thị về target
            target.chunk_ids.update(rec.chunk_ids)
            for cid in rec.chunk_ids:
                if cid in self.chunks:
                    self.chunks[cid].entity_ids.add(target.entity_id)
            if rec.canonical_name not in target.aliases:
                target.aliases.append(rec.canonical_name)
            for ed, nbr in list(self.adj.get(rec.entity_id, ())):
                if nbr == target.entity_id:
                    continue
                if (ed, nbr) not in self.adj[target.entity_id]:
                    self.adj[target.entity_id].append((ed, nbr))
            rec.chunk_ids.clear()
            merged += 1
        return merged

    def finalize_indexes(self) -> dict[str, int]:
        """Xây dựng hoàn chỉnh chỉ mục alias (accented/unaccented/trigram) và chỉ mục BM25."""
        self._coalesce_given_name_aliases()
        self.exact_accented_idx.clear()
        self.exact_unaccent_idx.clear()
        self.alias_entries.clear()

        seen_alias_entry: set[tuple[str, str]] = set()
        for eid, rec in self.entities.items():
            # Chỉ lập chỉ mục các thực thể thực sự có bằng chứng văn bản (hoặc thực thể gốc static KB)
            if not rec.chunk_ids and not eid.startswith(("P", "EV", "GRP", "LOC", "ART", "CON", "SRC")):
                continue
            for al in rec.aliases:
                aa = norm_accented_text(al)
                au = unaccent_text(al)
                if aa and eid not in self.exact_accented_idx[aa]:
                    self.exact_accented_idx[aa].append(eid)
                if au and eid not in self.exact_unaccent_idx[au]:
                    self.exact_unaccent_idx[au].append(eid)
                if au and (au, eid) not in seen_alias_entry:
                    seen_alias_entry.add((au, eid))
                    self.alias_entries.append((au, al, eid, rec.entity_type))

        self._bm25_df_u.clear()
        self._bm25_df_a.clear()
        self._bm25_tf_u.clear()
        self._bm25_tf_a.clear()
        tot_u, tot_a = 0, 0
        for cid, c in self.chunks.items():
            tf_u = Counter(c.tokens_unaccent)
            tf_a = Counter(c.tokens_accented)
            self._bm25_tf_u[cid] = tf_u
            self._bm25_tf_a[cid] = tf_a
            tot_u += len(c.tokens_unaccent)
            tot_a += len(c.tokens_accented)
            for t in tf_u:
                self._bm25_df_u[t] += 1
            for t in tf_a:
                self._bm25_df_a[t] += 1
        n_docs = max(1, len(self.chunks))
        self._avgdl_u = max(1.0, tot_u / n_docs)
        self._avgdl_a = max(1.0, tot_a / n_docs)

        return {
            "chunks": len(self.chunks),
            "entities": len(self.entities),
            "entities_with_chunks": sum(1 for e in self.entities.values() if e.chunk_ids),
            "edges": len(self.edges),
            "indexed_aliases": len(self.alias_entries),
            "sources": len({c.source_id for c in self.chunks.values()}),
        }

    @classmethod
    def from_flow1_files(
        cls,
        *,
        seed_jsonl: Path | None = DEFAULT_SEED_200_PATH,
        flow1_records_json: Path | None = DEFAULT_F1_VER3_RECORDS_PATH,
        verified_jsonl: Path | None = None,
        static_kb_path: Path | None = DEFAULT_KB_PATH,
    ) -> "PortableKnowledgeStore":
        store = cls()
        if static_kb_path and static_kb_path.exists():
            store.load_static_kb(static_kb_path)
        if seed_jsonl and seed_jsonl.exists():
            for line in seed_jsonl.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                src = str((r.get("citation") or {}).get("book_title") or r.get("source_title") or "unknown")
                tc = (r.get("context_envelope") or {}).get("time_context") or {}
                yr = tc.get("solar_year") if isinstance(tc.get("solar_year"), int) else None
                store.add_chunk_record(
                    chunk_id=str(r["case_id"]),
                    text=str(r["text"]),
                    source_title=src,
                    entities=r.get("entities") or [],
                    relations=r.get("relations") or [],
                    citation=r.get("citation"),
                    a_ref=r.get("a_ref"),
                    context_year=yr,
                )
        if flow1_records_json and flow1_records_json.exists():
            raw_txt = flow1_records_json.read_text(encoding="utf-8").strip()
            recs = json.loads(raw_txt) if raw_txt.startswith("[") else [json.loads(l) for l in raw_txt.splitlines() if l.strip()]
            for r in recs:
                store.add_chunk_record(
                    chunk_id=str(r.get("chunk_id") or r.get("case_id")),
                    text=str(r["text"]),
                    source_title=str(r.get("source_title") or (r.get("citation") or {}).get("book_title") or "unknown"),
                    entities=r.get("verified_entities") or r.get("entities") or [],
                    relations=r.get("verified_relations") or r.get("relations") or [],
                    citation=r.get("citation"),
                    a_ref=r.get("a_ref"),
                    context_year=r.get("context_year"),
                )
        if verified_jsonl and verified_jsonl.exists():
            for line in verified_jsonl.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                store.add_chunk_record(
                    chunk_id=str(r.get("case_id") or r.get("chunk_id")),
                    text=str(r["text"]),
                    source_title=str(r.get("source_title") or (r.get("citation") or {}).get("book_title") or "unknown"),
                    entities=r.get("entities") or [],
                    relations=r.get("relations") or [],
                    citation=r.get("citation"),
                    a_ref=r.get("a_ref"),
                    context_year=r.get("context_year"),
                )
        store.finalize_indexes()
        return store


class Flow2RetrievalEngine:
    """Động cơ truy xuất lai Luồng 2 (F2_ver1) với 5 tầng đầy đủ và hỗ trợ ablation."""

    def __init__(self, store: PortableKnowledgeStore) -> None:
        self.store = store

    def _filter_by_constraints(
        self,
        eids: Sequence[str],
        parsed: ParsedQuery,
        entity_type: str | None = None,
    ) -> list[str]:
        out: list[str] = []
        dyn_surname = _DYNASTY_SURNAME_MAP.get(parsed.dynasty_hint or "")
        for eid in eids:
            rec = self.store.entities.get(eid)
            if rec is None or not rec.chunk_ids:
                continue
            if entity_type and rec.entity_type != entity_type:
                continue
            # Chặn rò rỉ xuyên triều đại khi người dùng nêu rõ triều đại (vd "Thái Tông thời Lý" != "Trần Thái Tông")
            if dyn_surname and rec.entity_type == "Person":
                first_tok = unaccent_text(rec.canonical_name).split()[0] if rec.canonical_name else ""
                if first_tok in _ROYAL_DYNASTY_SURNAMES and first_tok != dyn_surname:
                    continue
            if parsed.year_range and rec.active_start_year is not None and rec.active_end_year is not None:
                y0, y1 = parsed.year_range
                tol = 5 if parsed.dynasty_hint else 25
                if rec.active_end_year < y0 - tol or rec.active_start_year > y1 + tol:
                    continue
            out.append(eid)
        return out

    def _match_note(self, query_str: str, rec: KBEntityRecord) -> tuple[str, str | None]:
        qu = unaccent_text(query_str)
        if qu in rec.taboo_aliases_unaccent or is_taboo_tontong_pair(query_str, rec.canonical_name):
            return (
                "TABOO_VARIANT",
                f"Khớp dị bản kỵ húy sử liệu của '{rec.canonical_name}' (biến thể: '{query_str}')",
            )
        if norm_accented_text(query_str) in {norm_accented_text(a) for a in rec.aliases}:
            return "EXACT_ACCENTED", None
        return "EXACT_UNACCENTED", None

    def link_query_entities(
        self,
        parsed: ParsedQuery,
        *,
        entity_type: str | None = None,
    ) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
        """Tầng 2: Trả về (status, matched_entities, did_you_mean)."""
        matched: list[dict[str, Any]] = []
        seen_eids: set[str] = set()

        def _append_matches(eids: Sequence[str], matched_phrase: str, match_tier: str) -> None:
            for eid in eids:
                if eid in seen_eids:
                    continue
                rec = self.store.entities[eid]
                # Kiểm tra 4 luật Veto G5 (cả trên cụm con lẫn toàn bộ core_unaccent với SHORT_ENTITY)
                if _g5_veto_conflict(unaccent_text(matched_phrase), unaccent_text(rec.canonical_name), rec.entity_type):
                    continue
                if parsed.query_kind == "SHORT_ENTITY" and _g5_veto_conflict(
                    parsed.core_unaccent, unaccent_text(rec.canonical_name), rec.entity_type
                ):
                    continue
                seen_eids.add(eid)
                mkind, mnote = self._match_note(matched_phrase, rec)
                if match_tier == "MULTI_ENTITY_NGRAM" and mkind == "EXACT_UNACCENTED":
                    mkind = "NGRAM_SPOTTED"
                matched.append({
                    "entity_id": rec.entity_id,
                    "entity_type": rec.entity_type,
                    "canonical_name": rec.canonical_name,
                    "aliases": rec.aliases[:8],
                    "active_years": [rec.active_start_year, rec.active_end_year]
                    if rec.active_start_year is not None
                    else None,
                    "chunk_count": len(rec.chunk_ids),
                    "match_kind": mkind,
                    "matched_surface": matched_phrase,
                    "match_note": mnote,
                })

        # Nấc A & B: Luôn kiểm tra Exact Accented / Unaccented toàn chuỗi trước (kể cả tên sự kiện dài >= 7 từ!)
        exact_full_hit = False
        for cand_acc, cand_unacc in [
            (parsed.norm_accented, parsed.norm_unaccent),
            (parsed.core_accented, parsed.core_unaccent),
        ]:
            if not cand_unacc:
                continue
            # Nấc A (có dấu)
            hits_a = self._filter_by_constraints(
                self.store.exact_accented_idx.get(cand_acc, ()), parsed, entity_type
            )
            if hits_a:
                _append_matches(hits_a, cand_acc, "EXACT_ACCENTED")
                exact_full_hit = bool(matched)
                if exact_full_hit:
                    break
            # Nấc B (không dấu)
            hits_u = self._filter_by_constraints(
                self.store.exact_unaccent_idx.get(cand_unacc, ()), parsed, entity_type
            )
            if hits_u:
                _append_matches(hits_u, cand_acc, "EXACT_UNACCENTED")
                exact_full_hit = bool(matched)
                if exact_full_hit:
                    break

        # Chặn rã N-gram trên SHORT_ENTITY bắt đầu bằng tiền tố phân loại địa danh/triều đại/bộ sử
        # (tránh "văn miếu bắc ninh" bị tách thành "văn miếu" + "bắc ninh" hoặc "đại việt sử ký" bị rã cụm)
        short_atomic_guard = parsed.query_kind == "SHORT_ENTITY" and (
            any(parsed.core_unaccent.startswith(p + " ") for p in PLACE_TYPE_PREFIXES)
            or parsed.core_unaccent.startswith(("nha ", "trieu ", "dai viet su ky"))
        )

        # Nấc C: Multi-Entity Longest N-Gram Spotting (cho NATURAL_QUESTION hoặc cụm có >= 2 thực thể)
        if not exact_full_hit and ((not matched and not short_atomic_guard) or parsed.query_kind == "NATURAL_QUESTION"):
            toks_u = parsed.norm_unaccent.split()
            toks_a = parsed.norm_accented.split()
            n = len(toks_u)
            used_pos: set[int] = set()
            for span_len in range(min(12, n), 0, -1):
                for i in range(0, n - span_len + 1):
                    if any(pos in used_pos for pos in range(i, i + span_len)):
                        continue
                    sub_u = " ".join(toks_u[i : i + span_len])
                    sub_a = " ".join(toks_a[i : i + span_len]) if len(toks_a) == n else sub_u
                    if sub_u in QUERY_GENERIC_SKIP or sub_u in VI_STOPWORDS:
                        continue
                    if span_len == 1 and len(sub_u) < 4:
                        continue
                    # Ưu tiên khớp có dấu trước, rồi không dấu
                    raw_hits = (
                        self.store.exact_accented_idx.get(sub_a, ())
                        or self.store.exact_unaccent_idx.get(sub_u, ())
                    )
                    hits = self._filter_by_constraints(raw_hits, parsed, entity_type)
                    if not hits:
                        continue
                    # Bỏ qua danh xưng mơ hồ 1-2 từ trong câu hỏi dài nếu chưa có năm cụ thể
                    if span_len == 1 and sub_u in AMBIGUOUS_TITLES:
                        continue
                    # Nếu cùng 1 cụm n-gram khớp nhiều thực thể (vd "nhà Trần" Group & Place), ưu tiên loại khớp type_hint hoặc nhiều chunk nhất
                    hits_sorted = sorted(
                        hits,
                        key=lambda eid: (
                            1 if self.store.entities[eid].entity_type in parsed.type_hints else 0,
                            len(self.store.entities[eid].chunk_ids),
                        ),
                        reverse=True,
                    )
                    # Giữ tối đa 2 ứng viên hàng đầu cho mỗi n-gram (trừ khi đồng danh dị thời cùng loại)
                    before_cnt = len(matched)
                    _append_matches(hits_sorted[:3], sub_a, "MULTI_ENTITY_NGRAM")
                    if len(matched) > before_cnt:
                        used_pos.update(range(i, i + span_len))

        # Sắp xếp thực thể khớp theo số chunk minh chứng giảm dần
        matched.sort(key=lambda x: (-int(x["chunk_count"]), x["entity_id"]))

        # Kiểm tra trạng thái AMBIGUOUS cho truy vấn ngắn đồng danh (vd "Thái Tông", "trận Bạch Đằng" không có năm)
        if matched:
            distinct_same_type = [
                m for m in matched
                if m["entity_type"] == matched[0]["entity_type"]
                and unaccent_text(m["matched_surface"]) == unaccent_text(matched[0]["matched_surface"])
            ]
            if (
                parsed.query_kind == "SHORT_ENTITY"
                and len(distinct_same_type) >= 2
                and not parsed.years
                and not parsed.dynasty_hint
            ):
                return "AMBIGUOUS", matched, []
            return "RESOLVED", matched, []

        # Nấc D: Soft Did-You-Mean (Trigram + JW + Levenshtein <= 2, KHÔNG tự sửa ngầm sang vua khác!)
        q_target = parsed.core_unaccent or parsed.norm_unaccent
        q_len = len(q_target)
        q_tri = _trigrams(q_target)
        scored_sugg: dict[str, tuple[float, KBEntityRecord, str]] = {}
        for au, raw_al, eid, etype in self.store.alias_entries:
            if len(au) < 3 or abs(q_len - len(au)) > max(5, q_len // 2):
                continue
            if entity_type and etype != entity_type:
                continue
            if au in QUERY_GENERIC_SKIP:
                continue
            rec = self.store.entities.get(eid)
            if rec is None or not rec.chunk_ids:
                continue
            # Áp 4 luật Veto G5 để không gợi ý sai loại/sai triều đại/sai số thứ tự!
            if _g5_veto_conflict(q_target, au, etype):
                continue
            au_tri = _trigrams(au)
            tg = len(q_tri & au_tri) / max(1, len(q_tri | au_tri))
            if tg < 0.25:
                continue
            jw = jaro_winkler(q_target, au)
            if jw < 0.72 and tg < 0.40:
                continue
            lev = _levenshtein(q_target, au)
            max_len = max(q_len, len(au), 1)
            lev_sim = 1.0 - (lev / max_len)
            sim = 0.45 * jw + 0.35 * tg + 0.20 * lev_sim
            if sim >= 0.65 and (lev <= max(2, len(q_target.split()) + 1) or tg >= 0.48):
                prev = scored_sugg.get(eid)
                if prev is None or sim > prev[0]:
                    scored_sugg[eid] = (sim, rec, raw_al)

        top_sugg = sorted(
            scored_sugg.values(),
            key=lambda x: (-x[0], -len(x[1].chunk_ids)),
        )[:3]
        did_you_mean = [
            {
                "entity_id": rec.entity_id,
                "entity_type": rec.entity_type,
                "canonical_name": rec.canonical_name,
                "matched_alias": al,
                "active_years": [rec.active_start_year, rec.active_end_year]
                if rec.active_start_year is not None
                else None,
                "similarity": round(sim, 4),
                "suggestion_text": (
                    f"Có phải bạn muốn tìm '{rec.canonical_name}' "
                    f"({rec.entity_type}"
                    + (f", {rec.active_start_year}–{rec.active_end_year}" if rec.active_start_year else "")
                    + ")?"
                ),
            }
            for sim, rec, al in top_sugg
        ]
        if did_you_mean:
            return "SUGGESTION_ONLY", [], did_you_mean
        return "NOT_FOUND", [], []

    def _score_graph_channel(
        self,
        matched_eids: Sequence[str],
        parsed: ParsedQuery,
    ) -> tuple[dict[str, float], dict[str, set[str]], list[dict[str, Any]]]:
        """Tầng 3 - Nhánh A: Duyệt đồ thị 1-2 hop + Edge Provenance + Intersection Boost + Hub Dampening."""
        chunk_scores: dict[str, float] = defaultdict(float)
        chunk_channels: dict[str, set[str]] = defaultdict(set)
        chunk_entity_hits: dict[str, set[str]] = defaultdict(set)
        chunk_rel_hits: dict[str, set[str]] = defaultdict(set)
        graph_facts: list[dict[str, Any]] = []
        seen_facts: set[tuple[str, str, str]] = set()
        matched_set = set(matched_eids)
        intent_set = set(parsed.relation_intents)

        for eid in matched_eids:
            rec = self.store.entities.get(eid)
            if rec is None:
                continue
            # Hop 0: Direct mention trong chunk
            for cid in rec.chunk_ids:
                chunk_scores[cid] += 1.0
                chunk_channels[cid].add("graph_hop0_mention")
                chunk_entity_hits[cid].add(eid)

            # Hop 1: Mọi cạnh VERIFIED nối trực tiếp với eid
            for edge, nbr_id in self.store.adj.get(eid, ()):
                rel_w = 1.6 if (intent_set and edge.relation_type in intent_set) else 1.0
                both_matched = edge.head_id in matched_set and edge.tail_id in matched_set
                if both_matched:
                    rel_w *= 2.0
                for cid in edge.chunk_ids:
                    chunk_scores[cid] += 0.9 * rel_w
                    chunk_channels[cid].add("graph_hop1_edge")
                    chunk_entity_hits[cid].add(eid)
                    chunk_rel_hits[cid].add(edge.relation_type)

                fkey = (edge.head_id, edge.relation_type, edge.tail_id)
                if fkey not in seen_facts and len(graph_facts) < 40:
                    seen_facts.add(fkey)
                    h_rec = self.store.entities.get(edge.head_id)
                    t_rec = self.store.entities.get(edge.tail_id)
                    sample_cid = next(iter(edge.chunk_ids), "")
                    sample_src = self.store.chunks[sample_cid].source_meta["book_title"] if sample_cid in self.store.chunks else ""
                    if h_rec and t_rec:
                        graph_facts.append({
                            "head_id": edge.head_id,
                            "head": f"{h_rec.canonical_name} ({h_rec.entity_type})",
                            "relation_type": edge.relation_type,
                            "tail_id": edge.tail_id,
                            "tail": f"{t_rec.canonical_name} ({t_rec.entity_type})",
                            "quote": edge.quote,
                            "source_title": sample_src,
                            "chunk_id": sample_cid,
                            "intent_matched": edge.relation_type in intent_set,
                            "both_query_entities": both_matched,
                        })

                # Hop 2: Chỉ mở rộng qua nút Event (hoặc cạnh SUPPORTS) kèm Hub-Explosion Dampening
                nbr_rec = self.store.entities.get(nbr_id)
                if nbr_rec and nbr_rec.entity_type == "Event":
                    deg = max(1, len(self.store.adj.get(nbr_id, ())))
                    damp = 0.5 / math.log2(2.0 + deg)
                    for edge2, nbr2_id in self.store.adj.get(nbr_id, ()):
                        if nbr2_id == eid:
                            continue
                        w2 = damp * (1.5 if (intent_set and edge2.relation_type in intent_set) else 1.0)
                        if nbr2_id in matched_set:
                            w2 *= 2.0
                        for cid2 in edge2.chunk_ids:
                            chunk_scores[cid2] += w2
                            chunk_channels[cid2].add("graph_hop2_event")
                            chunk_rel_hits[cid2].add(edge2.relation_type)

        # Graph Intersection Boost & Temporal Filter
        for cid in list(chunk_scores.keys()):
            n_hits = len(chunk_entity_hits.get(cid, ()))
            if len(matched_eids) >= 2 and n_hits >= 2:
                chunk_scores[cid] *= (1.0 + 0.8 * (n_hits - 1))
                chunk_channels[cid].add("graph_intersection")
            c_rec = self.store.chunks.get(cid)
            if c_rec and parsed.years and c_rec.context_year is not None:
                min_diff = min(abs(c_rec.context_year - y) for y in parsed.years)
                if min_diff <= 3:
                    chunk_scores[cid] *= 1.35
                elif min_diff > 15:
                    chunk_scores[cid] *= 0.35

        # Ưu tiên đưa facts khớp cả 2 thực thể / khớp intent lên đầu
        graph_facts.sort(key=lambda f: (not f["both_query_entities"], not f["intent_matched"], f["relation_type"]))
        return dict(chunk_scores), chunk_channels, graph_facts[:15]

    def _score_lexical_bm25(
        self,
        parsed: ParsedQuery,
        matched_entities: Sequence[Mapping[str, Any]],
        *,
        use_alias_expansion: bool = True,
    ) -> dict[str, float]:
        """Tầng 3 - Nhánh B: Dual-Form BM25 (có dấu + không dấu) + G5 Alias Query Expansion + Phrase Boost."""
        q_toks_u = list(parsed.content_tokens_unaccent)
        q_toks_a = list(parsed.content_tokens_accented)

        # Mở rộng truy vấn có kiểm soát bằng canonical_name + aliases không mơ hồ từ G5 KB
        expansion_phrases: list[str] = []
        if parsed.core_unaccent and len(parsed.core_unaccent.split()) >= 2:
            expansion_phrases.append(parsed.core_unaccent)
        if use_alias_expansion:
            for me in matched_entities:
                cn_u = unaccent_text(str(me["canonical_name"]))
                if cn_u and cn_u not in QUERY_GENERIC_SKIP:
                    expansion_phrases.append(cn_u)
                    for t in cn_u.split():
                        if len(t) >= 2 and t not in VI_STOPWORDS and t not in q_toks_u:
                            q_toks_u.append(t)
                for al in (me.get("aliases") or [])[:4]:
                    au = unaccent_text(str(al))
                    if au and len(au.split()) >= 2 and au not in AMBIGUOUS_TITLES and au not in expansion_phrases:
                        expansion_phrases.append(au)

        if not q_toks_u and not q_toks_a:
            return {}

        n_docs = max(1, len(self.store.chunks))
        k1, b = 1.5, 0.75
        scores: dict[str, float] = {}

        for cid, c_rec in self.store.chunks.items():
            tf_u = self.store._bm25_tf_u.get(cid, {})
            tf_a = self.store._bm25_tf_a.get(cid, {})
            dl_u = max(1, len(c_rec.tokens_unaccent))
            dl_a = max(1, len(c_rec.tokens_accented))

            s_u = 0.0
            for t in set(q_toks_u):
                f = tf_u.get(t, 0)
                if f <= 0:
                    continue
                df = self.store._bm25_df_u.get(t, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                s_u += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl_u / self.store._avgdl_u))

            s_a = 0.0
            for t in set(q_toks_a):
                f = tf_a.get(t, 0)
                if f <= 0:
                    continue
                df = self.store._bm25_df_a.get(t, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                s_a += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl_a / self.store._avgdl_a))

            base = 0.65 * s_u + 0.35 * s_a
            if base <= 0.0:
                continue

            # Exact phrase boost
            phrase_hits = sum(1 for ph in set(expansion_phrases) if ph and ph in c_rec.norm_unaccent)
            if phrase_hits > 0:
                base *= (1.0 + 0.35 * min(3, phrase_hits))

            # Temporal filter nhẹ trên lexical nếu query nêu năm cụ thể
            if parsed.years and c_rec.context_year is not None:
                min_diff = min(abs(c_rec.context_year - y) for y in parsed.years)
                if min_diff <= 3:
                    base *= 1.25
                elif min_diff > 20:
                    base *= 0.50

            scores[cid] = base
        return scores

    def _context_match_score(self, chunk: KBChunkRecord, parsed: ParsedQuery) -> float:
        """Tính độ khớp ngữ cảnh phụ trợ [0, 1] (title_modifiers, years, ordinal)."""
        checks = 0
        hits = 0
        for mod in parsed.title_modifiers:
            checks += 1
            if unaccent_text(mod) in chunk.norm_unaccent:
                hits += 1
        if parsed.years:
            checks += 1
            if any(str(y) in chunk.text for y in parsed.years) or (
                chunk.context_year is not None and any(abs(chunk.context_year - y) <= 3 for y in parsed.years)
            ):
                hits += 1
        if parsed.ordinal_hint is not None:
            checks += 1
            if str(parsed.ordinal_hint) in chunk.text:
                hits += 1
        if checks == 0:
            return 0.5
        return round(hits / checks, 4)

    def query(
        self,
        raw_query: str,
        *,
        mode: str = "INQUIRY_LEARNING",
        entity_type: str | None = None,
        year_from: int | None = None,
        year_to: int | None = None,
        top_k_sources: int = 5,
        max_passages_per_source: int = 2,
        include_graph_facts: bool = True,
        retrieval_strategy: str = "hybrid",  # hybrid | bm25_only | graph_only (dùng cho ablation benchmark!)
    ) -> dict[str, Any]:
        """Thực thi trọn vẹn Luồng 2 (F2_ver1) cho 1 truy vấn."""
        t0 = time.perf_counter()
        mode_norm = mode.upper() if mode.upper() in MODE_WEIGHTS else "INQUIRY_LEARNING"
        parsed = parse_query(raw_query)

        # Tầng 2: Entity Linking (luôn chạy để có status, matched_entities & did_you_mean)
        status, matched_entities, did_you_mean = self.link_query_entities(parsed, entity_type=entity_type)

        # Nếu là truy vấn lỗi chính tả (SUGGESTION_ONLY) hoặc không tìm thấy trong chế độ graph_only -> trả ngay an toàn!
        if status in {"SUGGESTION_ONLY", "NOT_FOUND"} and retrieval_strategy != "bm25_only":
            # Với câu hỏi tự nhiên không bắt được entity vẫn có thể fallback Lexical nếu có >= 2 từ khóa nội dung
            if parsed.query_kind == "SHORT_ENTITY" or retrieval_strategy == "graph_only":
                return {
                    "version": FLOW2_VERSION,
                    "mode": mode_norm,
                    "retrieval_strategy": retrieval_strategy,
                    "status": status,
                    "query_analysis": parsed.to_dict(),
                    "matched_entities": [],
                    "did_you_mean": did_you_mean,
                    "corroboration_flags": [],
                    "graph_facts": [],
                    "top_sources": [],
                    "flat_top_passages": [],
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }

        matched_eids = [m["entity_id"] for m in matched_entities]

        # Tầng 3: Truy xuất 2 nhánh + RRF (k=60)
        graph_scores: dict[str, float] = {}
        graph_channels: dict[str, set[str]] = defaultdict(set)
        graph_facts: list[dict[str, Any]] = []
        if retrieval_strategy in {"hybrid", "graph_only"} and matched_eids:
            graph_scores, graph_channels, graph_facts = self._score_graph_channel(matched_eids, parsed)

        lex_scores: dict[str, float] = {}
        if retrieval_strategy in {"hybrid", "bm25_only"}:
            lex_scores = self._score_lexical_bm25(
                parsed,
                matched_entities if retrieval_strategy == "hybrid" else (),
                use_alias_expansion=(retrieval_strategy == "hybrid"),
            )

        # Lọc theo khoảng năm người dùng yêu cầu (nếu có)
        def _year_ok(cid: str) -> bool:
            if year_from is None and year_to is None:
                return True
            cy = self.store.chunks[cid].context_year
            if cy is None:
                return True
            if year_from is not None and cy < year_from:
                return False
            if year_to is not None and cy > year_to:
                return False
            return True

        graph_ranked = [cid for cid, _ in sorted(graph_scores.items(), key=lambda x: -x[1]) if _year_ok(cid)]
        lex_ranked = [cid for cid, _ in sorted(lex_scores.items(), key=lambda x: -x[1]) if _year_ok(cid)]
        rank_g = {cid: idx + 1 for idx, cid in enumerate(graph_ranked)}
        rank_l = {cid: idx + 1 for idx, cid in enumerate(lex_ranked)}

        cand_cids = set(rank_g.keys()) | set(rank_l.keys())
        if not cand_cids:
            return {
                "version": FLOW2_VERSION,
                "mode": mode_norm,
                "retrieval_strategy": retrieval_strategy,
                "status": "NOT_FOUND" if not did_you_mean else "SUGGESTION_ONLY",
                "query_analysis": parsed.to_dict(),
                "matched_entities": matched_entities,
                "did_you_mean": did_you_mean,
                "corroboration_flags": [],
                "graph_facts": graph_facts if include_graph_facts else [],
                "top_sources": [],
                "flat_top_passages": [],
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        k_rrf = 60.0
        rrf_raw: dict[str, float] = {}
        for cid in cand_cids:
            val = 0.0
            if cid in rank_g:
                val += 1.2 / (k_rrf + rank_g[cid])
            if cid in rank_l:
                val += 1.0 / (k_rrf + rank_l[cid])
            rrf_raw[cid] = val
        max_rrf = max(rrf_raw.values()) or 1.0

        # Tầng 4: Xếp hạng hai trục V2 & Gom nhóm theo đầu sách (Source Diversification)
        chunk_scored: list[tuple[float, KBChunkRecord, dict[str, Any]]] = []
        for cid, rval in rrf_raw.items():
            c_rec = self.store.chunks[cid]
            rrf_hat = rval / max_rrf
            prio = compute_source_priority(c_rec.source_meta, mode_norm)
            ctx_m = self._context_match_score(c_rec, parsed)
            if retrieval_strategy == "bm25_only":
                # Baseline BM25-Only thuần không dùng thẩm quyền hai trục
                c_score = round(rrf_hat, 4)
            else:
                # Khóa thẩm quyền theo độ liên quan rrf_hat để nguồn chính sử không lấn át thực thể chỉ có ở dã sử
                c_score = round(0.65 * rrf_hat + 0.20 * (prio * (0.20 + 0.80 * rrf_hat)) + 0.15 * ctx_m, 4)
            chs = sorted(graph_channels.get(cid, set()) | ({"lexical_bm25"} if cid in rank_l else set()))
            chunk_scored.append((
                c_score,
                c_rec,
                {
                    "chunk_id": cid,
                    "source_id": c_rec.source_id,
                    "book_title": c_rec.source_meta["book_title"],
                    "section_title": c_rec.citation.get("volume_part") or c_rec.citation.get("section_title"),
                    "page_range": c_rec.citation.get("page_range"),
                    "context_year": c_rec.context_year,
                    "chunk_score": c_score,
                    "rrf_norm": round(rrf_hat, 4),
                    "source_priority": prio,
                    "context_match": ctx_m,
                    "channels": chs,
                    "text_excerpt": c_rec.text[:320] + ("..." if len(c_rec.text) > 320 else ""),
                },
            ))

        chunk_scored.sort(key=lambda x: (-x[0], x[1].chunk_id))
        flat_top = [item[2] for item in chunk_scored[: max(10, top_k_sources * max_passages_per_source)]]

        by_source: dict[str, list[tuple[float, KBChunkRecord, dict[str, Any]]]] = defaultdict(list)
        for tup in chunk_scored:
            by_source[tup[1].source_id].append(tup)

        direct_entity_sids = {
            self.store.chunks[cid].source_id
            for eid in matched_eids
            for cid in (self.store.entities[eid].chunk_ids if eid in self.store.entities else ())
            if cid in self.store.chunks
        }

        source_ranked: list[tuple[float, dict[str, Any]]] = []
        for sid, items in by_source.items():
            items.sort(key=lambda x: -x[0])
            smeta = items[0][1].source_meta
            best_c = items[0][0]
            best_rrf = float(items[0][2].get("rrf_norm", 0.0))
            prio = compute_source_priority(smeta, mode_norm)
            density = min(1.0, math.log(1.0 + len(items)) / math.log(6.0))
            has_direct = (sid in direct_entity_sids) or any(
                "graph_hop0_mention" in (x[2].get("channels") or ()) for x in items[:2]
            )
            # Saturating Relevance Gate (F2_ver3): nguồn có direct mention đạt best_rrf>=0.72 hưởng trọn thẩm quyền V2
            # (khắc phục thiệt thòi BM25 cổ văn của Toàn thư trước SGK), nguồn BM25 gián tiếp bị hãm mạnh để bảo vệ dã sử.
            rel_gate = min(1.0, best_rrf / 0.72) if has_direct else (best_rrf * 0.75)
            if retrieval_strategy == "bm25_only":
                s_score = round(best_c, 4)
            elif mode_norm in {"STUDENT_EXAM_PREP", "ACADEMIC_RESEARCH"}:
                s_score = round(0.44 * best_c + 0.46 * (prio * rel_gate) + 0.10 * (density * rel_gate), 4)
            else:
                s_score = round(0.60 * best_c + 0.30 * (prio * rel_gate) + 0.10 * (density * rel_gate), 4)
            source_ranked.append((
                s_score,
                {
                    "source_id": sid,
                    "book_title": smeta["book_title"],
                    "author_compiler": smeta.get("author_compiler"),
                    "source_tier_label": smeta.get("tier_label"),
                    "is_folk": bool(smeta.get("is_folk")),
                    "is_edu_standard": bool(smeta.get("is_edu_standard")),
                    "r_hist": smeta["r_hist"],
                    "p_edu": smeta["p_edu"],
                    "a_ref": smeta["a_ref"],
                    "priority_score": prio,
                    "source_score": s_score,
                    "matched_passage_count": len(items),
                    "passages": [x[2] for x in items[:max_passages_per_source]],
                },
            ))

        source_ranked.sort(key=lambda x: (-x[0], -x[1]["a_ref"]))
        top_sources = []
        for rank_i, (_, sdoc) in enumerate(source_ranked[:top_k_sources], 1):
            top_sources.append({"rank": rank_i, **sdoc})

        # Tầng 5: Cờ đối chứng đa nguồn (Corroboration & Folk-Only & Chronicle+Folk & Temporal Divergence)
        flags: list[str] = []
        direct_all_folk = bool(direct_entity_sids) and all(
            any(c.source_meta.get("is_folk") for c in self.store.chunks.values() if c.source_id == sid)
            for sid in direct_entity_sids
        )
        strong_non_folk = [
            s
            for s in top_sources
            if not s["is_folk"]
            and (
                s["source_id"] in direct_entity_sids
                or not direct_entity_sids
                or any(p.get("rrf_norm", 0.0) >= 0.45 for p in s["passages"])
            )
        ]
        strong_folk = [
            s
            for s in top_sources
            if s["is_folk"]
            and (
                s["source_id"] in direct_entity_sids
                or any(p.get("rrf_norm", 0.0) >= 0.45 for p in s["passages"])
            )
        ]
        if direct_all_folk or (top_sources and all(s["is_folk"] for s in top_sources)):
            flags.append("FOLK_ONLY_WARNING")
        elif len(strong_non_folk) >= 2:
            flags.append("CORROBORATED_MULTI_SOURCE")
        elif len(strong_non_folk) == 1 and len(strong_folk) >= 1:
            flags.append("CORROBORATED_CHRONICLE_AND_FOLK")

        top_years = [
            p["context_year"]
            for s in top_sources[:3]
            for p in s["passages"][:1]
            if isinstance(p.get("context_year"), int)
        ]
        if len(set(top_years)) >= 2 and (max(top_years) - min(top_years)) >= 5 and status == "RESOLVED":
            # Chỉ cảnh báo lệch năm khi không phải câu hỏi đa sự kiện/nhiều năm
            if len(matched_entities) == 1 and matched_entities[0]["entity_type"] == "Event":
                flags.append(f"TEMPORAL_DIVERGENCE_NOTE:{min(top_years)}_vs_{max(top_years)}")

        if status == "NOT_FOUND" and top_sources:
            status = "LEXICAL_FALLBACK"

        return {
            "version": FLOW2_VERSION,
            "mode": mode_norm,
            "retrieval_strategy": retrieval_strategy,
            "status": status,
            "query_analysis": parsed.to_dict(),
            "matched_entities": matched_entities,
            "did_you_mean": did_you_mean,
            "corroboration_flags": flags,
            "graph_facts": graph_facts if include_graph_facts else [],
            "top_sources": top_sources,
            "flat_top_passages": flat_top[:10],
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
