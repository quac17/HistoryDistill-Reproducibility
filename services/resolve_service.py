# -*- coding: utf-8 -*-
"""Khử trùng lặp danh xưng G2: Stage 0-3, Mask-Normalized ROC, Hard Veto & Margin Gate."""
from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from typing import Any

try:
    from api.db import postgres
except ImportError:  # Cho phép import các hàm thuần (normalize_surface, G2) trên Colab không cài DB
    postgres = None  # type: ignore[assignment]
from schema.extract import Alias, ExtractionResult

# Trọng số Rank-Order Centroid (Barron & Barrett, 1996) cho 3 chiều bằng chứng:
# Hạng 1: Hình thái & từ vựng lõi (lex) > Hạng 2: Láng giềng đồ thị & triều đại (rel) > Hạng 3: Ngữ cảnh (sem)
ROC_WEIGHTS: dict[str, float] = {
    "lex": 11.0 / 18.0,
    "rel": 5.0 / 18.0,
    "sem": 2.0 / 18.0,
}

ALPHA_JW = 0.60
ALPHA_CONTAIN = 0.40

TAU_BLOCK = 0.30
TAU_CONTAIN = 0.60
K_CAND = 15

TAU_HIGH = 0.85
TAU_LOW = 0.55
GAMMA_MARGIN = 0.10

DELTA_LIFE = 5
DELTA_EVENT_STAGE1 = 1
DELTA_EVENT_VETO = 2

POSTHUMOUS_RELATIONS: frozenset[str] = frozenset({
    "COMMEMORATED",
    "LEFT_HERITAGE",
    "INFLUENCED_BY",
})

CANONICAL_RANK_BY_ALIAS_TYPE: dict[str, int] = {
    "CURRICULUM_NAME": 1,
    "TEMPLE_NAME": 2,
    "REIGN_TITLE": 2,
    "BIRTH_NAME": 3,
    "POPULAR_TITLE": 3,
    "OFFICIAL_ROLE": 4,
    "FOLK_REVERENCE": 4,
    "FULL_POSTHUMOUS_TITLE": 5,
}

VERIFICATION_RANK: dict[str, int] = {
    "FLAGGED": 1,
    "DRAFT": 2,
    "VERIFIED": 3,
}

AMBIGUOUS_TITLES: frozenset[str] = frozenset({
    "vua",
    "nha vua",
    "hoang de",
    "thuong hoang",
    "thai thuong hoang",
    "chua",
    "tuong",
    "dai tuong",
    "tiet che",
    "quoc cong",
    "thai su",
    "cong chua",
    "hoang hau",
    "thai hau",
    "nguyen soai",
    "quan quan",
    "nha su",
    "su gia",
    "ong",
    "ba",
    "ngai",
    "ho",
    "chung",
    # Danh từ loại hình địa danh / di tích / sự kiện / tổ chức cộc
    "van mieu",
    "chua",
    "den",
    "lang",
    "mieu",
    "thanh",
    "song",
    "nui",
    "cua bien",
    "cua song",
    "tran",
    "chien dich",
    "trieu dinh",
    "nha nuoc",
})

_DOMAIN_PREFIXES: dict[str, tuple[str, ...]] = {
    "Person": (
        "quoc cong tiet che",
        "thai su thuong phu",
        "thai thuong hoang",
        "thuong tuong quan",
        "hoang de",
        "thuong hoang",
        "tiet che",
        "quoc cong",
        "dai tuong",
        "dai vuong",
        "cong chua",
        "thai hau",
        "hoang hau",
        "nguyen soai",
        "thai su",
        "tuong quan",
        "tuong",
        "chua",
        "vua",
    ),
    "Place": (
        "khuc song",
        "cua bien",
        "cua song",
        "tinh lo",
        "song",
        "nui",
        "dam",
        "thanh",
        "phu",
        "tran",
        "chau",
        "huyen",
        "lang",
        "cua",
    ),
    "Event": (
        "cuoc khoi nghia",
        "cuoc khang chien",
        "chien dich",
        "chien thang",
        "tran chien",
        "khoi nghia",
        "khang chien",
        "hoi nghi",
        "hoi the",
        "bien co",
        "su kien",
        "tran",
    ),
}


def canonical_rank_for(alias_type: str | None) -> int:
    if not alias_type:
        return 5
    return CANONICAL_RANK_BY_ALIAS_TYPE.get(alias_type, 5)


def normalize_surface(text: str) -> str:
    """Chuẩn hóa Unicode NFC -> bỏ dấu tiếng Việt, hạ chữ thường, gộp khoảng trắng."""
    nfc = unicodedata.normalize("NFC", text or "").strip().lower()
    nfc = nfc.replace("đ", "d").replace("Đ", "d")
    nfd = unicodedata.normalize("NFD", nfc)
    stripped = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
    cleaned = re.sub(r"[^\w\s]", " ", stripped, flags=re.UNICODE)
    return re.sub(r"\s+", " ", cleaned).strip()


def strip_domain_prefix(norm_text: str, entity_type: str | None) -> str:
    """Bóc tách tiền tố chức vụ/địa danh/sự kiện nhưng luôn giữ lại phần lõi nếu có."""
    if not norm_text or not entity_type:
        return norm_text
    prefixes = _DOMAIN_PREFIXES.get(entity_type, ())
    current = norm_text
    for prefix in prefixes:
        if current.startswith(prefix + " "):
            candidate = current[len(prefix) + 1:].strip()
            if len(candidate) >= 2:
                current = candidate
                break
    return current


def is_ambiguous_surface(surface_text: str) -> bool:
    return normalize_surface(surface_text) in AMBIGUOUS_TITLES


def jaro_winkler(s1: str, s2: str, prefix_scale: float = 0.1) -> float:
    """Độ tương đồng Jaro-Winkler chuẩn trong [0.0, 1.0]."""
    if s1 == s2:
        return 1.0
    len1, len2 = len(s1), len(s2)
    if len1 == 0 or len2 == 0:
        return 0.0

    match_dist = max(len1, len2) // 2 - 1
    if match_dist < 0:
        match_dist = 0

    s1_matches = [False] * len1
    s2_matches = [False] * len2
    matches = 0
    for i in range(len1):
        start = max(0, i - match_dist)
        end = min(i + match_dist + 1, len2)
        for j in range(start, end):
            if s2_matches[j] or s1[i] != s2[j]:
                continue
            s1_matches[i] = True
            s2_matches[j] = True
            matches += 1
            break

    if matches == 0:
        return 0.0

    transpositions = 0
    k = 0
    for i in range(len1):
        if not s1_matches[i]:
            continue
        while not s2_matches[k]:
            k += 1
        if s1[i] != s2[k]:
            transpositions += 1
        k += 1

    jaro = (
        matches / len1 + matches / len2 + (matches - transpositions / 2.0) / matches
    ) / 3.0

    prefix = 0
    for c1, c2 in zip(s1[:4], s2[:4]):
        if c1 == c2:
            prefix += 1
        else:
            break
    return min(1.0, jaro + prefix * prefix_scale * (1.0 - jaro))


def soft_contain(tokens_a: set[str], tokens_b: set[str]) -> float:
    if not tokens_a or not tokens_b:
        return 0.0
    return len(tokens_a & tokens_b) / min(len(tokens_a), len(tokens_b))


def _windowed_jaro_winkler(core_m: str, core_a: str) -> float:
    """Jaro-Winkler trên cửa sổ token trượt khi tên lõi >= 2 từ nằm trong danh hiệu dài."""
    base_jw = jaro_winkler(core_m, core_a)
    toks_m = core_m.split()
    toks_a = core_a.split()
    if len(toks_m) == len(toks_a) or min(len(toks_m), len(toks_a)) < 2:
        return base_jw
    short_s, long_toks, win_len = (
        (core_m, toks_a, len(toks_m))
        if len(toks_m) < len(toks_a)
        else (core_a, toks_m, len(toks_a))
    )
    best_win = base_jw
    for i in range(len(long_toks) - win_len + 1):
        sub = " ".join(long_toks[i:i + win_len])
        jw = jaro_winkler(short_s, sub)
        if jw > best_win:
            best_win = jw
    # Phạt nhẹ độ lệch độ dài để tên khớp chính xác luôn thắng tên ghép dài hơn
    return max(base_jw, 0.95 * best_win)


DISJOINT_RELATIONS: frozenset[str] = frozenset({
    "FAMILY_RELATION",
    "SUCCEEDED",
    "RIVAL_OF",
    "OPPOSED_IN",
})


def compute_token_idf(corpus_names: list[str]) -> dict[str, float]:
    """Tính IDF tự động trên kho tên thực thể + alias (không cần whitelist)."""
    doc_freq: Counter[str] = Counter()
    total = 0
    for name in corpus_names:
        toks = set(normalize_surface(name).split())
        if not toks:
            continue
        total += 1
        for tok in toks:
            doc_freq[tok] += 1
    if total == 0:
        return {}
    return {
        tok: math.log((total + 1.0) / (df + 1.0)) + 1.0
        for tok, df in doc_freq.items()
    }


def _extract_numeral_tokens(norm_text: str) -> tuple[str, ...]:
    return tuple(re.findall(r"\b\d+\b", norm_text))


def compute_idf_soft_tfidf(
    norm_m: str,
    norm_a: str,
    idf_map: dict[str, float] | None = None,
    soft_threshold: float = 0.85,
) -> tuple[float, float, bool]:
    """Trả về (soft_tfidf_sim, residual_mismatch, numeral_conflict)."""
    toks_m = norm_m.split()
    toks_a = norm_a.split()
    if not toks_m or not toks_a:
        return 0.0, 1.0, False

    nums_m = _extract_numeral_tokens(norm_m)
    nums_a = _extract_numeral_tokens(norm_a)
    numeral_conflict = bool(nums_m and nums_a and nums_m != nums_a)

    set_m = set(toks_m)
    set_a = set(toks_a)
    idf = idf_map or {}

    def w(tok: str) -> float:
        return idf.get(tok, 1.5)

    vec_m = {t: w(t) for t in set_m}
    vec_a = {t: w(t) for t in set_a}
    norm_vec_m = math.sqrt(sum(v * v for v in vec_m.values())) or 1.0
    norm_vec_a = math.sqrt(sum(v * v for v in vec_a.values())) or 1.0

    # SoftTFIDF (Cohen et al., 2003) + theo dõi token khớp mềm để tính phần dư IDF
    matched_m: set[str] = set()
    matched_a: set[str] = set()
    soft_dot = 0.0
    for tm, wm in vec_m.items():
        best_ta = None
        best_sim = 0.0
        for ta in vec_a:
            sim = 1.0 if tm == ta else jaro_winkler(tm, ta)
            if sim >= soft_threshold and sim > best_sim:
                best_sim = sim
                best_ta = ta
        if best_ta is not None:
            matched_m.add(tm)
            matched_a.add(best_ta)
            soft_dot += (wm / norm_vec_m) * (vec_a[best_ta] / norm_vec_a) * best_sim

    soft_tfidf = min(1.0, soft_dot)
    unmatched_idf = sum(vec_m[t] for t in set_m - matched_m) + sum(
        vec_a[t] for t in set_a - matched_a
    )
    total_idf = sum(vec_m.values()) + sum(vec_a.values())
    residual_mismatch = (unmatched_idf / total_idf) if total_idf > 0 else 0.0
    return soft_tfidf, residual_mismatch, numeral_conflict


def compute_lex_score_g5(
    mention_name: str,
    candidate_aliases: list[str],
    entity_type: str | None = None,
    idf_map: dict[str, float] | None = None,
    lambda_res: float = 0.45,
) -> tuple[float, float, bool]:
    """G5: Kết hợp SoftTFIDF trọng số IDF, phạt phần dư thông tin và xung đột chữ số."""
    norm_m = normalize_surface(mention_name)
    core_m = strip_domain_prefix(norm_m, entity_type)
    if not core_m:
        return 0.0, 1.0, False

    best_score = 0.0
    best_res = 1.0
    any_num_conflict = False
    for alias in candidate_aliases:
        norm_a = normalize_surface(alias)
        if norm_a in AMBIGUOUS_TITLES and norm_m != norm_a:
            continue
        soft_sim, res_mis, num_conf = compute_idf_soft_tfidf(norm_m, norm_a, idf_map)
        if num_conf:
            any_num_conflict = True
            continue
        core_a = strip_domain_prefix(norm_a, entity_type) or norm_a
        jw = _windowed_jaro_winkler(core_m, core_a)
        raw = 0.50 * jw + 0.50 * soft_sim
        penalized = max(0.0, raw - lambda_res * res_mis)
        if penalized > best_score:
            best_score = penalized
            best_res = res_mis
    return min(1.0, best_score), best_res, any_num_conflict


def passes_graph_disjointness(
    *,
    cand_entity_id: str,
    mention_name: str = "",
    chunk_neighbors: set[str] | None = None,
    disjoint_neighbor_ids: set[str] | None = None,
    mention_parent_place: str | None = None,
    cand_parent_place: str | None = None,
    negative_pairs: set[tuple[str, str]] | None = None,
) -> bool:
    """G5 Graph Disjointness Veto: chặn gộp khi có cạnh loại trừ, khác tỉnh/vùng, hoặc DIFFERENT_FROM."""
    if disjoint_neighbor_ids and cand_entity_id in disjoint_neighbor_ids:
        return False
    if chunk_neighbors and cand_entity_id in chunk_neighbors:
        # Một thực thể không thể tự có quan hệ loại trừ (cha-con, kế vị, đối thủ) với chính nó
        if disjoint_neighbor_ids and (chunk_neighbors & disjoint_neighbor_ids):
            return False
    if mention_parent_place and cand_parent_place:
        if normalize_surface(mention_parent_place) != normalize_surface(cand_parent_place):
            return False
    if negative_pairs and mention_name:
        if (normalize_surface(mention_name), cand_entity_id) in negative_pairs:
            return False
    return True


_PLACE_CONFLICT_PREFIXES: tuple[str, ...] = (
    "van mieu",
    "khuc song",
    "cua bien",
    "cua song",
    "chua",
    "den",
    "mieu",
    "lang",
    "thanh",
    "song",
    "nui",
    "phu",
    "tran",
    "chau",
    "huyen",
    "cua",
)


def has_place_modifier_conflict(norm_m: str, norm_a: str) -> bool:
    """Kiểm tra xung đột định ngữ khi 2 địa danh/di tích dùng chung danh từ loại hình đầu chuỗi."""
    for prefix in _PLACE_CONFLICT_PREFIXES:
        marker = prefix + " "
        if norm_m.startswith(marker) and norm_a.startswith(marker):
            mod_m = norm_m[len(marker):].strip()
            mod_a = norm_a[len(marker):].strip()
            if mod_m and mod_a:
                jw_mod = jaro_winkler(mod_m, mod_a)
                sc_mod = soft_contain(set(mod_m.split()), set(mod_a.split()))
                if jw_mod < 0.70 and sc_mod < 0.50:
                    return True
            break
    return False


def compute_lex_score(
    mention_name: str,
    candidate_aliases: list[str],
    entity_type: str | None = None,
) -> float:
    """Tính S_lex = max_a (0.60 * WindowedJW(core_m, core_a) + 0.40 * SoftContain(tokens))."""
    norm_m = normalize_surface(mention_name)
    core_m = strip_domain_prefix(norm_m, entity_type)
    tokens_m = set(core_m.split())
    if not core_m:
        return 0.0

    best = 0.0
    for alias in candidate_aliases:
        norm_a = normalize_surface(alias)
        # Không cho danh từ loại hình/chỉ trỏ cộc (is_ambiguous) khớp bao hàm vào cụm dài hơn
        if norm_a in AMBIGUOUS_TITLES and norm_m != norm_a:
            continue
        if entity_type == "Place" and has_place_modifier_conflict(norm_m, norm_a):
            best = max(best, 0.30 * jaro_winkler(norm_m, norm_a))
            continue
        core_a = strip_domain_prefix(norm_a, entity_type)
        if not core_a:
            continue
        jw = _windowed_jaro_winkler(core_m, core_a)
        sc = soft_contain(tokens_m, set(core_a.split()))
        score = ALPHA_JW * jw + ALPHA_CONTAIN * sc
        if score > best:
            best = score
    return min(1.0, best)


def compute_rel_score(
    chunk_neighbors: set[str],
    cand_neighbors: set[str],
    era_match: bool | None = None,
) -> tuple[float, bool]:
    """Tính S_rel (Collective ER) và cờ quan sát được để tránh phạt Cold-Start."""
    has_graph = bool(chunk_neighbors) and bool(cand_neighbors)
    has_era = era_match is not None
    if not has_graph and not has_era:
        return 0.0, False

    overlap = 0.0
    if has_graph:
        overlap = len(chunk_neighbors & cand_neighbors) / min(
            len(chunk_neighbors), len(cand_neighbors)
        )
    era_bonus = 1.0 if era_match else 0.0

    if has_graph and has_era:
        return min(1.0, 0.70 * overlap + 0.30 * era_bonus), True
    if has_graph:
        return min(1.0, overlap), True
    return era_bonus, True


def _char_word_ngrams(text: str) -> Counter[str]:
    norm = normalize_surface(text)
    if not norm:
        return Counter()
    tokens = norm.split()
    grams = Counter(f"w:{tok}" for tok in tokens)
    padded = f" {norm} "
    for i in range(max(0, len(padded) - 2)):
        grams[f"c:{padded[i:i + 3]}"] += 1
    return grams


def compute_sem_score(
    mention_context: str | None,
    cand_context: str | None,
) -> tuple[float, bool]:
    """Cosine ngữ cảnh nhẹ 100% CPU từ n-gram ký tự + từ vựng."""
    if not mention_context or not cand_context:
        return 0.0, False
    vec_a = _char_word_ngrams(mention_context)
    vec_b = _char_word_ngrams(cand_context)
    if not vec_a or not vec_b:
        return 0.0, False
    dot = sum(val * vec_b[k] for k, val in vec_a.items() if k in vec_b)
    norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
    norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0, False
    return min(1.0, dot / (norm_a * norm_b)), True


def compute_mask_normalized_roc(
    s_lex: float,
    s_rel: float,
    rel_observed: bool,
    s_sem: float,
    sem_observed: bool,
) -> float:
    """Tổng hợp điểm ROC chuẩn hóa theo mặt nạ tín hiệu hiện diện."""
    numerator = ROC_WEIGHTS["lex"] * s_lex
    denominator = ROC_WEIGHTS["lex"]
    if rel_observed:
        numerator += ROC_WEIGHTS["rel"] * s_rel
        denominator += ROC_WEIGHTS["rel"]
    if sem_observed:
        numerator += ROC_WEIGHTS["sem"] * s_sem
        denominator += ROC_WEIGHTS["sem"]
    return numerator / denominator if denominator > 0 else 0.0


def passes_temporal_veto(
    entity_type: str,
    context_year: int | None,
    active_start: int | None,
    active_end: int | None,
    relation_types: set[str] | None = None,
    mention_event_year: int | None = None,
) -> bool:
    """Cổng Veto cứng sử học (miễn trừ cận trên cho quan hệ hậu thế)."""
    if entity_type == "Person" and context_year is not None:
        if active_start is not None and context_year < active_start - DELTA_LIFE:
            return False
        posthumous_only = bool(relation_types) and relation_types.issubset(POSTHUMOUS_RELATIONS)
        if not posthumous_only and active_end is not None:
            if context_year > active_end + DELTA_LIFE:
                return False

    if entity_type == "Event":
        y_m = mention_event_year if mention_event_year is not None else context_year
        if y_m is not None and active_start is not None:
            if abs(y_m - active_start) > DELTA_EVENT_VETO:
                return False
    return True


def _plain(val: Any) -> Any:
    if val is None:
        return None
    if hasattr(val, "value") and not isinstance(val, (str, int, float, bool)):
        inner = val.value
        return inner.value if hasattr(inner, "value") else inner
    return val.value if hasattr(val, "value") else val


def extract_event_year(entity: Any, context_year: int | None = None) -> int | None:
    for field in ("solar_year_start", "era_year"):
        val = _plain(getattr(entity, field, None))
        if isinstance(val, int):
            return val
    name = _plain(getattr(entity, "canonical_name", None)) or ""
    match = re.search(r"\b(\d{3,4})\b", str(name))
    if match:
        return int(match.group(1))
    return context_year


def consolidate_intra_doc(
    result: ExtractionResult,
    standoff_mentions: list[dict[str, Any]] | None = None,
) -> tuple[ExtractionResult, dict[str, str]]:
    """Stage 0: Gom cụm đồng tham chiếu nội bộ chunk trước khi chạm DB."""
    if len(result.entities) <= 1:
        return result, {e.local_id: e.local_id for e in result.entities}

    entities = list(result.entities)
    parent = {e.local_id: e.local_id for e in entities}

    def find(lid: str) -> str:
        while parent[lid] != lid:
            parent[lid] = parent[parent[lid]]
            lid = parent[lid]
        return lid

    # 1. Hợp nhất qua standoff_mentions đã giải chiếu
    if standoff_mentions:
        span_to_entity: dict[tuple[int, int], str] = {}
        name_to_entity: dict[str, str] = {}
        for ent in entities:
            cname = _plain(ent.canonical_name) or ""
            span_to_entity[(ent.canonical_name.start, ent.canonical_name.end)] = ent.local_id
            norm = normalize_surface(cname)
            if norm and norm not in name_to_entity and not is_ambiguous_surface(cname):
                name_to_entity[norm] = ent.local_id
        for m in standoff_mentions:
            if m.get("resolution_status") != "RESOLVED":
                continue
            m_span = (m.get("start"), m.get("end"))
            ant = m.get("antecedent_canonical") or m.get("antecedent") or ""
            ant_norm = normalize_surface(ant)
            target_lid = name_to_entity.get(ant_norm)
            src_lid = span_to_entity.get(m_span)
            if target_lid and src_lid and src_lid != target_lid:
                parent[find(src_lid)] = find(target_lid)

    # 2. Hợp nhất thực thể cùng loại có tên lõi bao hàm nhau hoặc trùng norm_core
    for i, ent_a in enumerate(entities):
        type_a = _plain(ent_a.entity_type)
        name_a = str(_plain(ent_a.canonical_name) or "")
        core_a = strip_domain_prefix(normalize_surface(name_a), type_a)
        if not core_a or is_ambiguous_surface(name_a):
            continue
        toks_a = set(core_a.split())
        for ent_b in entities[i + 1:]:
            if find(ent_a.local_id) == find(ent_b.local_id):
                continue
            type_b = _plain(ent_b.entity_type)
            if type_a != type_b:
                continue
            name_b = str(_plain(ent_b.canonical_name) or "")
            core_b = strip_domain_prefix(normalize_surface(name_b), type_b)
            if not core_b or is_ambiguous_surface(name_b):
                continue
            toks_b = set(core_b.split())
            if core_a == core_b:
                # Giữ tên dài hơn/chính thức hơn làm đại diện
                if len(name_b) > len(name_a):
                    parent[find(ent_a.local_id)] = find(ent_b.local_id)
                else:
                    parent[find(ent_b.local_id)] = find(ent_a.local_id)
            elif type_a == "Person" and len(toks_a) >= 2 and len(toks_b) >= 2:
                if toks_a.issubset(toks_b):
                    parent[find(ent_a.local_id)] = find(ent_b.local_id)
                elif toks_b.issubset(toks_a):
                    parent[find(ent_b.local_id)] = find(ent_a.local_id)

    remap = {e.local_id: find(e.local_id) for e in entities}
    if all(k == v for k, v in remap.items()):
        return result, remap

    kept_by_id: dict[str, Any] = {}
    for ent in entities:
        root_id = remap[ent.local_id]
        if ent.local_id == root_id:
            kept_by_id[root_id] = ent.model_copy(deep=True)

    for ent in entities:
        root_id = remap[ent.local_id]
        if ent.local_id == root_id:
            continue
        root = kept_by_id[root_id]
        existing_aliases = {normalize_surface(a.alias_name) for a in root.aliases}
        existing_aliases.add(normalize_surface(root.canonical_name.value))
        surf = ent.canonical_name.value
        if normalize_surface(surf) not in existing_aliases:
            root.aliases.append(
                Alias(
                    alias_name=surf,
                    alias_type="INTRA_DOC_COREF",
                    quote=ent.canonical_name.quote,
                    start=ent.canonical_name.start,
                    end=ent.canonical_name.end,
                )
            )
            existing_aliases.add(normalize_surface(surf))
        for al in ent.aliases:
            if normalize_surface(al.alias_name) not in existing_aliases:
                root.aliases.append(al)
                existing_aliases.add(normalize_surface(al.alias_name))

    new_relations = []
    seen_rel_keys: set[tuple[Any, ...]] = set()
    for rel in result.relations:
        new_h = remap[rel.head_local_id]
        new_t = remap[rel.tail_local_id]
        if new_h == new_t:
            continue
        key = (
            new_h,
            rel.relation_type.value,
            new_t,
            _plain(rel.role) or "",
            _plain(rel.place_role) or "",
        )
        if key in seen_rel_keys:
            continue
        seen_rel_keys.add(key)
        new_relations.append(
            rel.model_copy(update={"head_local_id": new_h, "tail_local_id": new_t})
        )

    consolidated = result.model_copy(
        update={
            "entities": list(kept_by_id.values()),
            "relations": new_relations,
        }
    )
    return consolidated, remap


def score_candidates_g2(
    *,
    mention_name: str,
    entity_type: str | None,
    candidates: list[dict[str, Any]],
    context_year: int | None = None,
    mention_event_year: int | None = None,
    relation_types: set[str] | None = None,
    chunk_neighbors: set[str] | None = None,
    mention_context: str | None = None,
    idf_map: dict[str, float] | None = None,
    mention_parent_place: str | None = None,
    negative_pairs: set[tuple[str, str]] | None = None,
    use_g5: bool = True,
) -> dict[str, Any]:
    """Chấm điểm G2/G5 (Hard Veto + Graph Disjointness + IDF-SoftTFIDF/ROC + Margin Gate)."""
    if is_ambiguous_surface(mention_name):
        return {
            "decision": "FLAGGED",
            "status": "FLAGGED",
            "entity_id": None,
            "canonical_name": None,
            "score": 0.0,
            "margin": 0.0,
            "candidates": [],
            "reason": "ambiguous_surface",
        }

    scored: list[dict[str, Any]] = []
    chunk_nbrs = chunk_neighbors or set()

    for cand in candidates:
        if entity_type is not None and cand.get("entity_type") != entity_type:
            continue
        if cand.get("merged_into_id") is not None:
            continue

        cand_type = cand.get("entity_type") or entity_type or ""
        if not passes_temporal_veto(
            cand_type,
            context_year=context_year,
            active_start=cand.get("active_start_year"),
            active_end=cand.get("active_end_year"),
            relation_types=relation_types,
            mention_event_year=mention_event_year,
        ):
            continue

        if use_g5 and not passes_graph_disjointness(
            cand_entity_id=cand["entity_id"],
            mention_name=mention_name,
            chunk_neighbors=chunk_nbrs,
            disjoint_neighbor_ids=set(cand.get("disjoint_ids") or ()),
            mention_parent_place=mention_parent_place,
            cand_parent_place=cand.get("parent_place"),
            negative_pairs=negative_pairs,
        ):
            continue

        aliases = list(cand.get("aliases") or [])
        if cand.get("canonical_name") and cand["canonical_name"] not in aliases:
            aliases.insert(0, cand["canonical_name"])

        if use_g5 and idf_map is not None:
            s_lex, _, num_conf = compute_lex_score_g5(
                mention_name, aliases, cand_type, idf_map=idf_map, lambda_res=0.35
            )
            if num_conf:
                continue
        else:
            s_lex = compute_lex_score(mention_name, aliases, cand_type)
        cand_nbrs = set(cand.get("neighbors") or ())
        era_match: bool | None = None
        if context_year is not None and (
            cand.get("active_start_year") is not None or cand.get("active_end_year") is not None
        ):
            era_match = passes_temporal_veto(
                cand_type,
                context_year=context_year,
                active_start=cand.get("active_start_year"),
                active_end=cand.get("active_end_year"),
                relation_types=relation_types,
                mention_event_year=mention_event_year,
            )

        s_rel, rel_obs = compute_rel_score(chunk_nbrs, cand_nbrs, era_match)
        s_sem, sem_obs = compute_sem_score(mention_context, cand.get("context_text"))
        s_final = compute_mask_normalized_roc(s_lex, s_rel, rel_obs, s_sem, sem_obs)

        scored.append({
            "entity_id": cand["entity_id"],
            "canonical_name": cand["canonical_name"],
            "entity_type": cand_type,
            "score": round(s_final, 4),
            "s_lex": round(s_lex, 4),
            "s_rel": round(s_rel, 4),
            "s_sem": round(s_sem, 4),
            "rel_observed": rel_obs,
            "sem_observed": sem_obs,
        })

    scored.sort(key=lambda item: item["score"], reverse=True)
    if not scored:
        return {
            "decision": "NEW_MINT",
            "status": "FLAGGED",
            "entity_id": None,
            "canonical_name": None,
            "score": 0.0,
            "margin": 0.0,
            "candidates": [],
            "reason": "no_surviving_candidates",
        }

    top1 = scored[0]
    top2_score = scored[1]["score"] if len(scored) > 1 else 0.0
    margin = round(top1["score"] - top2_score, 4)

    if top1["score"] >= TAU_HIGH and margin >= GAMMA_MARGIN:
        return {
            "decision": "MATCHED",
            "status": "matched",
            "entity_id": top1["entity_id"],
            "canonical_name": top1["canonical_name"],
            "score": top1["score"],
            "margin": margin,
            "candidates": scored[:5],
            "reason": "roc_auto_merge",
        }

    if top1["score"] < TAU_LOW:
        return {
            "decision": "NEW_MINT",
            "status": "FLAGGED",
            "entity_id": None,
            "canonical_name": None,
            "score": top1["score"],
            "margin": margin,
            "candidates": scored[:5],
            "reason": "below_tau_low",
        }

    return {
        "decision": "FLAGGED",
        "status": "FLAGGED",
        "entity_id": None,
        "canonical_name": None,
        "score": top1["score"],
        "margin": margin,
        "candidates": scored[:5],
        "reason": "grey_zone_or_low_margin",
    }


def _fetch_timespan_exact(cur, entity: Any) -> dict[str, Any] | None:
    gran = _plain(getattr(entity, "temporal_granularity", None))
    y_start = _plain(getattr(entity, "solar_year_start", None))
    y_end = _plain(getattr(entity, "solar_year_end", None))
    era_id = _plain(getattr(entity, "era_id", None))
    l_month = _plain(getattr(entity, "lunar_month", None))
    l_day = _plain(getattr(entity, "lunar_day", None))
    if y_start is None and era_id is None:
        return None
    cur.execute(
        """
        SELECT d.entity_id, d.canonical_name
        FROM dim_entities d
        JOIN entity_timespans t ON t.entity_id = d.entity_id
        WHERE d.entity_type = 'TimeSpan'
          AND d.merged_into_id IS NULL
          AND (%s::text IS NULL OR t.temporal_granularity = %s)
          AND t.solar_year_start IS NOT DISTINCT FROM %s
          AND t.solar_year_end IS NOT DISTINCT FROM %s
          AND t.era_id IS NOT DISTINCT FROM %s
          AND t.lunar_month IS NOT DISTINCT FROM %s
          AND t.lunar_day IS NOT DISTINCT FROM %s
        LIMIT 2
        """,
        (gran, gran, y_start, y_end, era_id, l_month, l_day),
    )
    rows = cur.fetchall()
    return dict(rows[0]) if len(rows) == 1 else None


def _fetch_exact_non_ambiguous(
    cur,
    norm_core: str,
    entity_type: str | None,
    *,
    context_year: int | None = None,
    mention_event_year: int | None = None,
    relation_types: set[str] | None = None,
) -> dict[str, Any] | None:
    if not norm_core:
        return None
    cur.execute(
        """
        SELECT DISTINCT e.entity_id, e.canonical_name, e.entity_type,
               COALESCE(e.active_start_year, p.birth_year) AS active_start_year,
               COALESCE(e.active_end_year, p.death_year) AS active_end_year
        FROM dim_entities e
        LEFT JOIN entity_persons p ON p.entity_id = e.entity_id
        LEFT JOIN entity_aliases a ON a.entity_id = e.entity_id
        WHERE e.merged_into_id IS NULL
          AND (%s::text IS NULL OR e.entity_type = %s)
          AND (
              COALESCE(a.norm_alias, lower(a.alias_name)) = %s
              OR lower(e.canonical_name) = %s
          )
          AND COALESCE(a.is_ambiguous, FALSE) = FALSE
        LIMIT 5
        """,
        (entity_type, entity_type, norm_core, norm_core),
    )
    rows = [dict(r) for r in cur.fetchall()]
    surviving = [
        r
        for r in rows
        if passes_temporal_veto(
            r["entity_type"],
            context_year=context_year,
            active_start=r.get("active_start_year"),
            active_end=r.get("active_end_year"),
            relation_types=relation_types,
            mention_event_year=mention_event_year,
        )
    ]
    if entity_type == "Event" and mention_event_year is not None:
        surviving = [
            r
            for r in surviving
            if r.get("active_start_year") is not None
            and abs(mention_event_year - int(r["active_start_year"])) <= DELTA_EVENT_STAGE1
        ]
    return surviving[0] if len(surviving) == 1 else None


def _fetch_blocking_candidates(
    cur,
    norm_core: str,
    entity_type: str | None,
    limit: int = K_CAND,
) -> list[dict[str, Any]]:
    if not norm_core:
        return []
    cur.execute(
        """
        SELECT e.entity_id, e.canonical_name, e.entity_type, e.merged_into_id,
               COALESCE(e.active_start_year, p.birth_year) AS active_start_year,
               COALESCE(e.active_end_year, p.death_year) AS active_end_year,
               ARRAY_REMOVE(ARRAY_AGG(DISTINCT a.alias_name), NULL) AS aliases
        FROM dim_entities e
        LEFT JOIN entity_persons p ON p.entity_id = e.entity_id
        LEFT JOIN entity_aliases a ON a.entity_id = e.entity_id
        WHERE e.merged_into_id IS NULL
          AND (%s::text IS NULL OR e.entity_type = %s)
          AND (
              similarity(COALESCE(a.norm_alias, lower(a.alias_name)), %s) >= %s
              OR word_similarity(%s, COALESCE(a.norm_alias, lower(a.alias_name))) >= %s
              OR similarity(lower(e.canonical_name), %s) >= %s
          )
        GROUP BY e.entity_id, e.canonical_name, e.entity_type, e.merged_into_id,
                 e.active_start_year, e.active_end_year, p.birth_year, p.death_year
        LIMIT %s
        """,
        (
            entity_type,
            entity_type,
            norm_core,
            TAU_BLOCK,
            norm_core,
            TAU_CONTAIN,
            norm_core,
            TAU_BLOCK,
            limit,
        ),
    )
    return [dict(r) for r in cur.fetchall()]


def resolve_mention_g2(
    cur,
    entity: Any,
    *,
    context_year: int | None = None,
    relation_types: set[str] | None = None,
    chunk_neighbors: set[str] | None = None,
    mention_context: str | None = None,
) -> dict[str, Any]:
    """Pipeline G2 Stage 1 + Stage 2 dùng cursor PostgreSQL hiện hành."""
    entity_type = _plain(entity.entity_type)
    surface = str(_plain(entity.canonical_name) or "")
    if is_ambiguous_surface(surface):
        return {
            "decision": "FLAGGED",
            "status": "FLAGGED",
            "entity_id": None,
            "canonical_name": None,
            "score": 0.0,
            "margin": 0.0,
            "candidates": [],
            "reason": "ambiguous_surface",
        }

    if entity_type == "TimeSpan":
        hit = _fetch_timespan_exact(cur, entity)
        if hit:
            return {
                "decision": "MATCHED",
                "status": "matched",
                "entity_id": hit["entity_id"],
                "canonical_name": hit["canonical_name"],
                "score": 1.0,
                "margin": 1.0,
                "candidates": [],
                "reason": "timespan_calendar_exact",
            }

    norm_core = strip_domain_prefix(normalize_surface(surface), entity_type)
    event_year = extract_event_year(entity, context_year) if entity_type == "Event" else None

    exact = _fetch_exact_non_ambiguous(
        cur,
        norm_core,
        entity_type,
        context_year=context_year,
        mention_event_year=event_year,
        relation_types=relation_types,
    )
    if exact:
        return {
            "decision": "MATCHED",
            "status": "matched",
            "entity_id": exact["entity_id"],
            "canonical_name": exact["canonical_name"],
            "score": 1.0,
            "margin": 1.0,
            "candidates": [],
            "reason": "stage1_exact_alias",
        }

    candidates = _fetch_blocking_candidates(cur, norm_core, entity_type)
    return score_candidates_g2(
        mention_name=surface,
        entity_type=entity_type,
        candidates=candidates,
        context_year=context_year,
        mention_event_year=event_year,
        relation_types=relation_types,
        chunk_neighbors=chunk_neighbors,
        mention_context=mention_context,
    )


def lookup_alias(alias_name: str, entity_type: str | None = None) -> list[dict[str, Any]]:
    norm_core = strip_domain_prefix(normalize_surface(alias_name), entity_type)
    with postgres() as conn:
        rows = conn.execute(
            """
            SELECT DISTINCT e.entity_id, e.canonical_name, e.entity_type
            FROM dim_entities e
            LEFT JOIN entity_aliases a ON a.entity_id = e.entity_id
            WHERE e.merged_into_id IS NULL
              AND (
                  e.canonical_name = %(name)s
                  OR a.alias_name = %(name)s
                  OR a.norm_alias = %(norm)s
              )
            """,
            {"name": alias_name, "norm": norm_core},
        ).fetchall()
    result = [dict(row) for row in rows]
    if entity_type is not None:
        result = [row for row in result if row["entity_type"] == entity_type]
    return result


def resolve_alias(alias_name: str, entity_type: str | None = None) -> dict[str, Any]:
    """Giữ nguyên contract API /resolve-entity (status, entity_id, canonical_name)."""
    if is_ambiguous_surface(alias_name):
        return {"status": "FLAGGED", "entity_id": None, "canonical_name": None}
    norm_core = strip_domain_prefix(normalize_surface(alias_name), entity_type)
    with postgres() as conn:
        with conn.cursor() as cur:
            exact = _fetch_exact_non_ambiguous(cur, norm_core, entity_type)
            if exact:
                return {
                    "status": "matched",
                    "entity_id": exact["entity_id"],
                    "canonical_name": exact["canonical_name"],
                }
            candidates = _fetch_blocking_candidates(cur, norm_core, entity_type)
            scored = score_candidates_g2(
                mention_name=alias_name,
                entity_type=entity_type,
                candidates=candidates,
            )
            if scored["decision"] == "MATCHED":
                return {
                    "status": "matched",
                    "entity_id": scored["entity_id"],
                    "canonical_name": scored["canonical_name"],
                }
    return {"status": "FLAGGED", "entity_id": None, "canonical_name": None}
