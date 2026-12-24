# -*- coding: utf-8 -*-
"""Chuẩn bị dữ liệu Dual-Layer BIO (NER) và Typed-Marker RE cho PhoBERT."""
from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from schema.catalogs import (
    FAMILY_ROLES,
    PLACE_ROLES,
    RELATION_PAIRS,
    EntityType,
    RelationType,
)

ATOMIC_ENTITY_TYPES: tuple[str, ...] = (
    EntityType.PERSON.value,
    EntityType.PLACE.value,
    EntityType.GROUP.value,
    EntityType.TIMESPAN.value,
    EntityType.CONCEPT.value,
    EntityType.SOURCE.value,
)
COMPOSITE_ENTITY_TYPES: tuple[str, ...] = (
    EntityType.EVENT.value,
    EntityType.ARTIFACT.value,
)
ALL_ENTITY_TYPES: tuple[str, ...] = ATOMIC_ENTITY_TYPES + COMPOSITE_ENTITY_TYPES

ENTITY_TYPE_VI: dict[str, str] = {
    "Person": "người",
    "Group": "tổ_chức",
    "Event": "sự_kiện",
    "Place": "địa_điểm",
    "TimeSpan": "thời_gian",
    "Artifact": "hiện_vật",
    "Concept": "khái_niệm",
    "Source": "nguồn",
}


def build_bio_labels(entity_types: Sequence[str]) -> list[str]:
    labels = ["O"]
    for etype in entity_types:
        labels.append(f"B-{etype}")
        labels.append(f"I-{etype}")
    return labels


ATOMIC_BIO_LABELS: list[str] = build_bio_labels(ATOMIC_ENTITY_TYPES)
COMPOSITE_BIO_LABELS: list[str] = build_bio_labels(COMPOSITE_ENTITY_TYPES)
FLAT_BIO_LABELS: list[str] = build_bio_labels(ALL_ENTITY_TYPES)


def build_re_labels() -> list[str]:
    labels = ["NO_RELATION"]
    for rel in RelationType:
        if rel.value == "FAMILY_RELATION":
            for role in sorted(FAMILY_ROLES):
                labels.append(f"FAMILY_RELATION:{role}")
        elif rel.value == "RESIDED_AT":
            for place_role in sorted(PLACE_ROLES):
                labels.append(f"RESIDED_AT:{place_role}")
        else:
            labels.append(rel.value)
    return labels


RE_LABELS: list[str] = build_re_labels()  # 38 lớp: NO_RELATION + 37 quan hệ chi tiết
RE_LABEL_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(RE_LABELS)}

ALLOWED_TYPE_PAIRS: set[tuple[str, str]] = set()
for _pairs in RELATION_PAIRS.values():
    ALLOWED_TYPE_PAIRS.update(_pairs)

_TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]", re.UNICODE)
_ARCHAIC_HYPHEN_RE = re.compile(r"(?<=[^\W\d_])-(?=[^\W\d_])", re.UNICODE)
DEFAULT_MAX_LOCATED_IN_CHAR_DIST = 220


def normalize_archaic_hyphens_preserve_len(text: str) -> str:
    """Chuyển dấu gạch nối cổ giữa 2 chữ cái (vd 'Trần-Thủ-Độ') thành khoảng trắng, giữ nguyên 100% độ dài & offset ký tự."""
    return _ARCHAIC_HYPHEN_RE.sub(" ", text)


def is_valid_re_candidate_pair(
    text: str,
    head: dict[str, Any],
    tail: dict[str, Any],
    *,
    max_located_in_char_dist: int = DEFAULT_MAX_LOCATED_IN_CHAR_DIST,
) -> bool:
    """Kiểm tra cặp ứng viên RE hợp lệ theo schema và lọc khoảng cách cho LOCATED_IN (Place -> Place)."""
    if head.get("local_id") == tail.get("local_id"):
        return False
    if (head["entity_type"], tail["entity_type"]) not in ALLOWED_TYPE_PAIRS:
        return False
    if (
        max_located_in_char_dist > 0
        and head["entity_type"] == "Place"
        and tail["entity_type"] == "Place"
    ):
        gap = max(0, max(int(head["start"]), int(tail["start"])) - min(int(head["end"]), int(tail["end"])))
        if gap > max_located_in_char_dist:
            return False
    return True

_TITLE_PREFIX_WORDS = frozenset({
    "vua", "chúa", "tướng", "hoàng", "đế", "vương", "thái", "sư", "công",
    "tiết", "chế", "quân", "nhà", "triều", "trận", "khởi", "nghĩa", "sông",
    "thành", "tỉnh", "châu", "phủ", "năm", "tháng", "ngày", "thế", "kỉ", "kỷ",
})

_REL_CUE_GROUPS: dict[str, tuple[str, ...]] = {
    "command": ("chỉ huy", "lãnh đạo", "thống lĩnh", "cầm quân", "đánh", "tiến đánh", "phục kích", "vây", "hạ thành", "chiếm"),
    "participate": ("tham gia", "giúp", "phối hợp", "cùng", "hưởng ứng"),
    "oppose": ("chống", "địch", "xâm lược", "tấn công", "kéo vào", "đối phó"),
    "place": ("tại", "ở", "trên sông", "vùng", "miền", "đến", "về"),
    "time": ("năm", "tháng", "ngày", "thời", "thế kỉ", "thế kỷ", "niên hiệu", "khi"),
    "author": ("soạn", "viết", "sáng tác", "tác phẩm", "ban hành", "biên soạn", "vẽ", "chữ"),
    "found_rule": ("lập", "sáng lập", "dựng", "lên ngôi", "trị vì", "xưng", "đổi tên"),
    "capital": ("kinh đô", "đóng đô", "dời đô", "thủ phủ"),
    "located": ("thuộc", "tỉnh", "huyện", "phủ", "nay là", "châu"),
    "reside": ("quê", "người", "sinh", "mất", "tại", "làng", "động"),
    "family": ("con", "cha", "mẹ", "vợ", "chồng", "anh", "em", "hoàng tử", "công chúa"),
    "succeed": ("nối ngôi", "nhường ngôi", "kế vị", "sau khi"),
    "serve_gov": ("làm quan", "giữ chức", "trấn giữ", "cai quản", "tổng đốc", "thứ sử", "kinh lược"),
    "rebel": ("khởi nghĩa", "nổi dậy", "chống lại"),
    "strategy": ("kế sách", "chiến thuật", "chính sách", "chủ trương", "ngụ binh"),
}


_DATA_ROOT = Path(__file__).resolve().parents[2] / "data"
_GAZETTEER_CACHE: dict[str, set[str]] | None = None

_FIXED_DOMAIN_CUES: dict[str, tuple[str, ...]] = {
    "Event": (
        "khởi nghĩa", "cuộc khởi nghĩa", "cuộc kháng chiến", "chiến thắng", "đại phá",
        "trận", "chiến dịch", "cải cách", "dời đô", "tập trận", "đánh dẹp",
    ),
    "Artifact": (
        "chiếu", "hịch", "bộ luật", "luật lệ", "đại cáo", "chùa", "tháp", "đền", "văn miếu",
    ),
    "Place": (
        "sông", "núi", "thành", "phủ", "châu", "huyện", "làng", "cửa", "ải", "đảo", "quần đảo",
    ),
}


def build_postgresql_gazetteer(data_root: Path | None = None) -> dict[str, set[str]]:
    """Nạp từ điển tri thức miền cố định từ danh mục PostgreSQL (`init_reference.json`, `seed.json`)."""
    global _GAZETTEER_CACHE
    if data_root is None and _GAZETTEER_CACHE is not None:
        return _GAZETTEER_CACHE

    root = data_root or _DATA_ROOT
    gz: dict[str, set[str]] = {etype: set() for etype in ALL_ENTITY_TYPES}
    gz["__ganzhi__"] = set()
    gz["__era__"] = set()
    gz["__event_cue__"] = set(_FIXED_DOMAIN_CUES["Event"])

    ref_path = root / "init_reference.json"
    if ref_path.is_file():
        ref = json.loads(ref_path.read_text(encoding="utf-8"))
        stems = ref.get("ganzhi_stems", [])
        branches = ref.get("ganzhi_branches", [])
        for i in range(60):
            if stems and branches:
                pair = f"{stems[i % len(stems)]} {branches[i % len(branches)]}".lower()
                gz["TimeSpan"].add(pair)
                gz["__ganzhi__"].add(pair)
        for era in ref.get("eras", []):
            era_name = " ".join(str(era.get("era_name", "")).lower().split())
            king_name = " ".join(str(era.get("king_name", "")).lower().split())
            dynasty_name = " ".join(str(era.get("dynasty_name", "")).lower().split())
            if era_name:
                gz["TimeSpan"].add(era_name)
                gz["__era__"].add(era_name)
            if king_name:
                gz["Person"].add(king_name)
            if dynasty_name:
                gz["Group"].add(dynasty_name)

    seed_path = root / "seed.json"
    if seed_path.is_file():
        seed_data = json.loads(seed_path.read_text(encoding="utf-8"))
        for cluster in seed_data.get("clusters", []):
            for ent in cluster.get("entities", []):
                etype = ent.get("entity_type")
                name = " ".join(str(ent.get("canonical_name", "")).lower().split())
                if etype in gz and len(name) >= 2:
                    gz[etype].add(name)
            for alias in cluster.get("aliases", []):
                aname = " ".join(str(alias.get("alias_name", "")).lower().split())
                eid = str(alias.get("entity_id", ""))
                if len(aname) >= 2:
                    if eid.startswith("P"):
                        gz["Person"].add(aname)
                    elif eid.startswith("GRP"):
                        gz["Group"].add(aname)
                    elif eid.startswith("LOC"):
                        gz["Place"].add(aname)

    for etype, cues in _FIXED_DOMAIN_CUES.items():
        for cue in cues:
            gz[etype].add(cue)

    if data_root is None:
        _GAZETTEER_CACHE = gz
    return gz


def build_train_lexicon(
    train_cases: Sequence[dict[str, Any]],
    *,
    include_gazetteer: bool = True,
) -> dict[str, set[str]]:
    """Thu thập từ điển cụm từ từ tập train và (mặc định V4) danh mục PostgreSQL cố định."""
    lex: dict[str, set[str]] = {}
    if include_gazetteer:
        for etype, phrases in build_postgresql_gazetteer().items():
            if not etype.startswith("__"):
                lex[etype] = set(phrases)
    for case in train_cases:
        for ent in case.get("entities", []):
            name = " ".join(ent["canonical_name"].lower().split())
            if len(name) >= 2:
                lex.setdefault(ent["entity_type"], set()).add(name)
    return lex


def extract_token_features(
    tokens: Sequence[Any],
    idx: int,
    lexicon: dict[str, set[str]] | None = None,
    gazetteer: dict[str, set[str]] | None = None,
) -> dict[str, Any]:
    """Đặc trưng ngữ cảnh từ + PostgreSQL Gazetteer dùng chung cho huấn luyện và suy luận."""
    tok = tokens[idx]
    surf = tok.surface
    low = surf.lower()
    prev1 = tokens[idx - 1].surface.lower() if idx > 0 else "<BOS>"
    prev2 = tokens[idx - 2].surface.lower() if idx > 1 else "<BOS2>"
    next1 = tokens[idx + 1].surface.lower() if idx + 1 < len(tokens) else "<EOS>"
    next2 = tokens[idx + 2].surface.lower() if idx + 2 < len(tokens) else "<EOS2>"
    feats: dict[str, Any] = {
        "word": low,
        "prefix2": low[:2],
        "suffix2": low[-2:],
        "is_title": surf[:1].isupper(),
        "is_upper": surf.isupper(),
        "is_digit": surf.isdigit(),
        "has_digit": any(ch.isdigit() for ch in surf),
        "is_hist_cue": low in _TITLE_PREFIX_WORDS,
        "prev_word": prev1,
        "prev2_word": prev2,
        "next_word": next1,
        "next2_word": next2,
        "prev_title": tokens[idx - 1].surface[:1].isupper() if idx > 0 else False,
        "next_title": tokens[idx + 1].surface[:1].isupper() if idx + 1 < len(tokens) else False,
        "bigram_prev": f"{prev1}_{low}",
        "bigram_next": f"{low}_{next1}",
    }

    # N-gram windows chứa token idx để khớp thực thể nhiều âm tiết (1..4 từ)
    windows: set[str] = {low, f"{prev1} {low}", f"{low} {next1}", f"{prev1} {low} {next1}"}
    if idx > 1:
        windows.add(f"{prev2} {prev1} {low}")
    if idx + 2 < len(tokens):
        windows.add(f"{low} {next1} {next2}")

    if lexicon:
        for etype, phrases in lexicon.items():
            if etype.startswith("__"):
                continue
            if any(w in phrases for w in windows):
                feats[f"lex_{etype}"] = True

    gz = gazetteer if gazetteer is not None else build_postgresql_gazetteer()
    for etype in ALL_ENTITY_TYPES:
        phrases = gz.get(etype, set())
        if any(w in phrases for w in windows):
            feats[f"gz_{etype}"] = True
    if any(w in gz.get("__ganzhi__", set()) for w in windows):
        feats["gz_ganzhi"] = True
    if any(w in gz.get("__era__", set()) for w in windows):
        feats["gz_era"] = True
    if any(w in gz.get("__event_cue__", set()) for w in windows):
        feats["gz_event_cue"] = True
    return feats


def viterbi_decode_bio(
    tokens: Sequence[TokenSpan],
    probs: Sequence[Sequence[float]],
    labels: Sequence[str],
) -> list[str]:
    """Giải mã Viterbi có ràng buộc ngữ pháp BIO (cấm O->I-X, B-X->I-Y, mở đầu bằng I-*)."""
    n_tok = len(tokens)
    n_lbl = len(labels)
    if n_tok == 0 or n_lbl == 0:
        return []

    import math

    log_probs = [
        [math.log(max(1e-9, float(probs[t][c]))) for c in range(n_lbl)]
        for t in range(n_tok)
    ]

    # Ma trận chuyển trạng thái hợp lệ BIO
    trans = [[-1e4 for _ in range(n_lbl)] for _ in range(n_lbl)]
    for prev_i, prev_lbl in enumerate(labels):
        for cur_i, cur_lbl in enumerate(labels):
            if cur_lbl == "O" or cur_lbl.startswith("B-"):
                # Khuyến khích nối tiếp cùng loại bằng I-X thay vì B-X liên tiếp nếu là ký tự chữ/số
                if prev_lbl != "O" and cur_lbl.startswith("B-") and prev_lbl.split("-", 1)[1] == cur_lbl.split("-", 1)[1]:
                    trans[prev_i][cur_i] = -0.15
                else:
                    trans[prev_i][cur_i] = 0.0
            elif cur_lbl.startswith("I-"):
                cur_type = cur_lbl.split("-", 1)[1]
                if prev_lbl in (f"B-{cur_type}", f"I-{cur_type}"):
                    trans[prev_i][cur_i] = 0.15

    dp = [[-1e9 for _ in range(n_lbl)] for _ in range(n_tok)]
    back = [[0 for _ in range(n_lbl)] for _ in range(n_tok)]

    for c, lbl in enumerate(labels):
        start_penalty = -1e4 if lbl.startswith("I-") else 0.0
        dp[0][c] = log_probs[0][c] + start_penalty

    for t in range(1, n_tok):
        is_alnum = any(ch.isalnum() for ch in tokens[t].surface)
        for c in range(n_lbl):
            best_score = -1e12
            best_prev = 0
            for p in range(n_lbl):
                t_score = trans[p][c]
                if not is_alnum and labels[c].startswith("I-"):
                    t_score -= 0.5
                sc = dp[t - 1][p] + t_score + log_probs[t][c]
                if sc > best_score:
                    best_score = sc
                    best_prev = p
            dp[t][c] = best_score
            back[t][c] = best_prev

    best_last = max(range(n_lbl), key=lambda c: dp[n_tok - 1][c])
    seq_ids = [0] * n_tok
    seq_ids[n_tok - 1] = best_last
    for t in range(n_tok - 2, -1, -1):
        seq_ids[t] = back[t + 1][seq_ids[t + 1]]

    return merge_adjacent_bio(tokens, [labels[i] for i in seq_ids])


def apply_gazetteer_postprocessing(
    text: str,
    entities: list[dict[str, Any]],
    gazetteer: dict[str, set[str]] | None = None,
) -> list[dict[str, Any]]:
    """Hậu xử lý bổ sung các span độ chính xác cao từ danh mục PostgreSQL (`Source`, `TimeSpan` niên hiệu/năm) chưa bị phủ."""
    gz = gazetteer if gazetteer is not None else build_postgresql_gazetteer()
    out = list(entities)
    atomic_types = set(ATOMIC_ENTITY_TYPES)

    def _has_atomic_overlap(s: int, e: int) -> bool:
        return any(
            ent["entity_type"] in atomic_types and not (int(ent["end"]) <= s or e <= int(ent["start"]))
            for ent in out
        )

    # 1. Khôi phục mốc năm rõ ràng "Năm/năm 938" nếu mô hình bỏ sót
    for m in re.finditer(r"\b([Nn]ăm\s+\d{3,4})\b", text):
        s, e = m.span(1)
        if not _has_atomic_overlap(s, e):
            out.append({
                "entity_type": "TimeSpan",
                "canonical_name": text[s:e],
                "start": s,
                "end": e,
                "confidence": 0.90,
            })

    # 2. Khôi phục niên hiệu triều đại từ init_reference.json (khi đứng cạnh "niên hiệu" hoặc "năm thứ")
    for era in sorted(gz.get("__era__", set()), key=len, reverse=True):
        if len(era) < 4:
            continue
        for m in re.finditer(re.escape(era), text, flags=re.IGNORECASE):
            s, e = m.span(0)
            ctx = text[max(0, s - 16) : min(len(text), e + 16)].lower()
            if ("niên hiệu" in ctx or "năm thứ" in ctx or "đời" in ctx) and not _has_atomic_overlap(s, e):
                out.append({
                    "entity_type": "TimeSpan",
                    "canonical_name": text[s:e],
                    "start": s,
                    "end": e,
                    "confidence": 0.88,
                })

    # 3. Khôi phục thực thể Source chuẩn từ seed.json ("Đại Việt sử ký toàn thư", "Khâm định Việt sử thông giám cương mục", ...)
    for src_name in sorted(gz.get("Source", set()), key=len, reverse=True):
        if len(src_name) < 8:
            continue
        for m in re.finditer(re.escape(src_name), text, flags=re.IGNORECASE):
            s, e = m.span(0)
            if not _has_atomic_overlap(s, e):
                # Không đè nếu đã có Artifact trùng hoàn toàn
                if any(int(ent["start"]) == s and int(ent["end"]) == e for ent in out):
                    continue
                out.append({
                    "entity_type": "Source",
                    "canonical_name": text[s:e],
                    "start": s,
                    "end": e,
                    "confidence": 0.90,
                })

    out.sort(key=lambda x: (int(x["start"]), int(x["end"]), x["entity_type"]))
    for idx, item in enumerate(out, 1):
        item["local_id"] = f"e{idx}"
    return out


def merge_adjacent_bio(tokens: Sequence[TokenSpan], tags: Sequence[str]) -> list[str]:
    """Nối các token liên tiếp có cùng nhãn thực thể (trừ dấu câu) bị tách thành B-X B-X."""
    out = list(tags)
    for i in range(1, len(out)):
        if out[i].startswith("B-") and out[i - 1] != "O" and "-" in out[i - 1]:
            cur_type = out[i].split("-", 1)[1]
            prev_type = out[i - 1].split("-", 1)[1]
            surf = tokens[i].surface
            if cur_type == prev_type and any(ch.isalnum() for ch in surf):
                out[i] = f"I-{cur_type}"
    return out


def extract_re_pair_features(
    text: str,
    head: dict[str, Any],
    tail: dict[str, Any],
) -> dict[str, Any]:
    """Trích đặc trưng có cấu trúc cho cặp (head, tail) dựa trên ngữ cảnh nằm giữa và hai bên."""
    h_start, h_end = int(head["start"]), int(head["end"])
    t_start, t_end = int(tail["start"]), int(tail["end"])
    h_type, t_type = head["entity_type"], tail["entity_type"]
    forward = h_start <= t_start
    nested = (h_start <= t_start and t_end <= h_end) or (t_start <= h_start and h_end <= t_end)

    if nested:
        span_inner = text[max(h_start, t_start):min(h_end, t_end)].lower()
        between_str = text[min(h_start, t_start):max(h_end, t_end)].lower()
        dist = 0
    elif forward:
        between_str = text[h_end:t_start].lower()
        dist = max(0, t_start - h_end)
        span_inner = ""
    else:
        between_str = text[t_end:h_start].lower()
        dist = max(0, h_start - t_end)
        span_inner = ""

    between_words = re.findall(r"\w+", between_str, flags=re.UNICODE)
    left_str = text[max(0, min(h_start, t_start) - 40):min(h_start, t_start)].lower()
    right_str = text[max(h_end, t_end):min(len(text), max(h_end, t_end) + 40)].lower()
    left_words = re.findall(r"\w+", left_str, flags=re.UNICODE)[-3:]
    right_words = re.findall(r"\w+", right_str, flags=re.UNICODE)[:3]

    feats: dict[str, Any] = {
        "type_pair": f"{h_type}->{t_type}",
        "direction": "fwd" if forward else "bwd",
        "type_dir": f"{h_type}->{t_type}|{'fwd' if forward else 'bwd'}",
        "is_nested": nested,
        "head_contains_tail": (h_start <= t_start and t_end <= h_end),
        "tail_contains_head": (t_start <= h_start and h_end <= t_end),
        "dist_zero": dist == 0,
        "dist_short": dist <= 25,
        "dist_med": 25 < dist <= 80,
        "dist_long": dist > 80,
        "word_gap_bucket": "0" if len(between_words) == 0 else ("1-3" if len(between_words) <= 3 else ("4-8" if len(between_words) <= 8 else "9+")),
    }
    for w in between_words[:15]:
        feats[f"btw_{w}"] = True
    for i in range(len(between_words[:15]) - 1):
        feats[f"btw2_{between_words[i]}_{between_words[i+1]}"] = True
    for w in left_words:
        feats[f"left_{w}"] = True
    for w in right_words:
        feats[f"right_{w}"] = True

    h_words = re.findall(r"\w+", text[h_start:h_end].lower(), flags=re.UNICODE)[:4]
    t_words = re.findall(r"\w+", text[t_start:t_end].lower(), flags=re.UNICODE)[:4]
    for w in h_words:
        feats[f"hw_{w}"] = True
    for w in t_words:
        feats[f"tw_{w}"] = True
    if span_inner:
        feats["nested_match"] = True

    ctx_check = f" {between_str} {' '.join(left_words)} {' '.join(right_words)} "
    for group_name, cues in _REL_CUE_GROUPS.items():
        if any(cue in ctx_check for cue in cues):
            feats[f"cue_{group_name}"] = True
            feats[f"type_cue_{h_type}_{t_type}_{group_name}"] = True
    return feats


@dataclass(frozen=True)
class TokenSpan:
    surface: str
    segmented: str
    start: int
    end: int


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            rows.append(json.loads(line))
    return rows


def align_segmented_words(text: str, segmented_words: Sequence[str]) -> list[TokenSpan]:
    """Ánh xạ ngược từ danh sách từ đã tách (vd VnCoreNLP) về vị trí ký tự chính xác trong text."""
    spans: list[TokenSpan] = []
    cursor = 0
    length = len(text)
    for word in segmented_words:
        if not word:
            continue
        raw_parts = word.split("_")
        # Khớp tuần tự từng âm tiết qua khoảng trắng tùy chọn trong text
        pattern_parts = [re.escape(part) for part in raw_parts if part]
        if not pattern_parts:
            continue
        regex = re.compile(r"\s*".join(pattern_parts))
        match = regex.search(text, cursor)
        if match is not None and match.start() - cursor <= 20:
            start, end = match.start(), match.end()
            spans.append(TokenSpan(surface=text[start:end], segmented=word, start=start, end=end))
            cursor = end
        else:
            # Fallback tìm trực tiếp từng ký tự không trắng
            while cursor < length and text[cursor].isspace():
                cursor += 1
            plain = word.replace("_", " ")
            idx = text.find(plain, cursor)
            if idx != -1:
                spans.append(TokenSpan(surface=text[idx:idx + len(plain)], segmented=word, start=idx, end=idx + len(plain)))
                cursor = idx + len(plain)
    return spans


def tokenize_with_offsets(
    text: str,
    word_segmenter: Callable[[str], list[str]] | None = None,
    *,
    normalize_hyphens: bool = True,
) -> list[TokenSpan]:
    """Tách từ kèm [start, end] chính xác trên văn bản gốc (tự chuẩn hóa gạch nối cổ mà vẫn giữ nguyên offset)."""
    norm_text = normalize_archaic_hyphens_preserve_len(text) if normalize_hyphens else text
    if word_segmenter is not None:
        words = word_segmenter(norm_text)
        aligned = align_segmented_words(norm_text, words)
        if aligned:
            return [
                TokenSpan(surface=text[t.start:t.end], segmented=t.segmented, start=t.start, end=t.end)
                for t in aligned
            ]
    return [
        TokenSpan(surface=text[m.start():m.end()], segmented=m.group(0), start=m.start(), end=m.end())
        for m in _TOKEN_PATTERN.finditer(norm_text)
    ]


def _assign_bio_layer(
    tokens: Sequence[TokenSpan],
    entities: Sequence[dict[str, Any]],
    allowed_types: set[str],
) -> tuple[list[str], int]:
    tags = ["O"] * len(tokens)
    boundary_mismatches = 0
    layer_entities = [e for e in entities if e["entity_type"] in allowed_types]
    # Ưu tiên cụm dài hơn trước nếu trong cùng tầng vẫn còn lồng nhau (vd Group trong Group)
    ordered = sorted(layer_entities, key=lambda e: (-(e["end"] - e["start"]), e["start"]))

    for ent in ordered:
        e_start, e_end, etype = ent["start"], ent["end"], ent["entity_type"]
        matched_indices: list[int] = []
        for idx, tok in enumerate(tokens):
            if tok.end <= e_start or tok.start >= e_end:
                continue
            if tok.start < e_start or tok.end > e_end:
                boundary_mismatches += 1
            matched_indices.append(idx)
        if not matched_indices:
            continue
        if any(tags[idx] != "O" for idx in matched_indices):
            # Không ghi đè nếu đã bị thực thể dài hơn cùng tầng chiếm
            continue
        for pos, idx in enumerate(matched_indices):
            prefix = "B-" if pos == 0 else "I-"
            tags[idx] = f"{prefix}{etype}"
    return tags, boundary_mismatches


def encode_dual_layer_bio(
    case: dict[str, Any],
    word_segmenter: Callable[[str], list[str]] | None = None,
) -> dict[str, Any]:
    """Mã hóa một ca gold thành Dual-Layer BIO (Đầu A nguyên tử + Đầu B sự kiện/tác phẩm)."""
    text = case["text"]
    tokens = tokenize_with_offsets(text, word_segmenter=word_segmenter)
    entities = case.get("entities", [])
    atomic_tags, mis_a = _assign_bio_layer(tokens, entities, set(ATOMIC_ENTITY_TYPES))
    composite_tags, mis_c = _assign_bio_layer(tokens, entities, set(COMPOSITE_ENTITY_TYPES))
    flat_tags, mis_f = _assign_bio_layer(tokens, entities, set(ALL_ENTITY_TYPES))
    return {
        "case_id": case["case_id"],
        "text": text,
        "tokens": tokens,
        "atomic_tags": atomic_tags,
        "composite_tags": composite_tags,
        "flat_tags": flat_tags,
        "boundary_mismatches": mis_a + mis_c,
        "flat_boundary_mismatches": mis_f,
    }


def decode_bio_sequence(
    text: str,
    tokens: Sequence[TokenSpan],
    tags: Sequence[str],
    confidences: Sequence[float] | None = None,
) -> list[dict[str, Any]]:
    """Giải mã một chuỗi nhãn BIO thành danh sách thực thể có [start, end] khớp văn bản gốc."""
    entities: list[dict[str, Any]] = []
    n = len(tokens)
    i = 0
    while i < n:
        tag = tags[i]
        if tag == "O" or "-" not in tag:
            i += 1
            continue
        _, etype = tag.split("-", 1)
        j = i + 1
        while j < n and tags[j] == f"I-{etype}":
            j += 1
        start = tokens[i].start
        end = tokens[j - 1].end
        span_probs = [
            float(confidences[k]) if confidences is not None else 1.0
            for k in range(i, j)
        ]
        entities.append({
            "entity_type": etype,
            "canonical_name": text[start:end],
            "start": start,
            "end": end,
            "confidence": min(span_probs) if span_probs else 1.0,
        })
        i = j
    return entities


def decode_dual_layer_bio(
    text: str,
    tokens: Sequence[TokenSpan],
    atomic_tags: Sequence[str],
    composite_tags: Sequence[str],
    atomic_probs: Sequence[float] | None = None,
    composite_probs: Sequence[float] | None = None,
) -> list[dict[str, Any]]:
    """Hợp nhất đầu ra của 2 tầng BIO thành danh sách thực thể kèm local_id."""
    ent_a = decode_bio_sequence(text, tokens, atomic_tags, atomic_probs)
    ent_c = decode_bio_sequence(text, tokens, composite_tags, composite_probs)
    combined = ent_a + ent_c
    seen: set[tuple[str, int, int]] = set()
    unique: list[dict[str, Any]] = []
    for item in sorted(combined, key=lambda x: (x["start"], x["end"], x["entity_type"])):
        key = (item["entity_type"], item["start"], item["end"])
        if key in seen:
            continue
        seen.add(key)
        unique.append(item)
    for idx, item in enumerate(unique, 1):
        item["local_id"] = f"e{idx}"
    return unique


def format_re_label(relation: dict[str, Any]) -> str:
    rtype = relation["relation_type"]
    if rtype == "FAMILY_RELATION" and relation.get("role"):
        return f"FAMILY_RELATION:{relation['role']}"
    if rtype == "RESIDED_AT" and relation.get("place_role"):
        return f"RESIDED_AT:{relation['place_role']}"
    return rtype


def parse_re_label(label: str) -> tuple[str, str | None, str | None]:
    if label.startswith("FAMILY_RELATION:"):
        return "FAMILY_RELATION", label.split(":", 1)[1], None
    if label.startswith("RESIDED_AT:"):
        return "RESIDED_AT", None, label.split(":", 1)[1]
    return label, None, None


def render_typed_marker_text(
    text: str,
    head: dict[str, Any],
    tail: dict[str, Any],
    *,
    segmented_tokens: Sequence[TokenSpan] | None = None,
) -> str:
    """Chèn dấu câu đánh dấu loại chủ thể (Zhou & Chen 2021), xử lý đúng cả thực thể lồng nhau."""
    h_vi = ENTITY_TYPE_VI.get(head["entity_type"], head["entity_type"].lower())
    t_vi = ENTITY_TYPE_VI.get(tail["entity_type"], tail["entity_type"].lower())

    h_len = head["end"] - head["start"]
    t_len = tail["end"] - tail["start"]

    # Thứ tự tại cùng vị trí: thẻ mở dài hơn đi trước, thẻ đóng ngắn hơn đi trước
    events: list[tuple[int, int, int, str]] = [
        (head["start"], 1, -h_len, f"@ * {h_vi} * "),
        (tail["start"], 1, -t_len, f"# ^ {t_vi} ^ "),
        (head["end"], 0, h_len, " @"),
        (tail["end"], 0, t_len, " #"),
    ]
    events.sort(key=lambda item: (item[0], item[1], item[2]))

    out: list[str] = []
    norm_text = normalize_archaic_hyphens_preserve_len(text)
    cursor = 0
    for pos, _, _, marker in events:
        if pos > cursor:
            out.append(norm_text[cursor:pos])
            cursor = pos
        out.append(marker)
    if cursor < len(norm_text):
        out.append(norm_text[cursor:])
    marked = "".join(out)

    if segmented_tokens:
        # Chuyển khoảng trắng trong từ ghép nếu cần đồng bộ với tokenizer PhoBERT
        return re.sub(r"\s+", " ", marked).strip()
    return re.sub(r"\s+", " ", marked).strip()


def _jitter_entity_span(
    text: str,
    ent: dict[str, Any],
    tokens: Sequence[TokenSpan],
    rng: random.Random,
) -> dict[str, Any]:
    """Làm nhiễu nhẹ biên thực thể (+-1 token) mô phỏng sai số ranh giới của tầng NER (Strategy 5)."""
    s, e = int(ent["start"]), int(ent["end"])
    tok_indices = [i for i, t in enumerate(tokens) if not (t.end <= s or t.start >= e)]
    if not tok_indices:
        return dict(ent)

    first_i, last_i = tok_indices[0], tok_indices[-1]
    choices: list[tuple[int, int]] = []
    # Co 1 token nếu thực thể có từ 2 token trở lên
    if last_i > first_i:
        choices.append((tokens[first_i + 1].start, e))
        choices.append((s, tokens[last_i - 1].end))
    # Giãn 1 token sang trái hoặc phải nếu không vượt quá câu
    if first_i > 0 and "\n" not in text[tokens[first_i - 1].start : s]:
        choices.append((tokens[first_i - 1].start, e))
    if last_i + 1 < len(tokens) and "\n" not in text[e : tokens[last_i + 1].end]:
        choices.append((s, tokens[last_i + 1].end))

    valid_choices = [(ns, ne) for ns, ne in choices if 0 <= ns < ne <= len(text) and (ns, ne) != (s, e)]
    if not valid_choices:
        return dict(ent)
    ns, ne = rng.choice(valid_choices)
    out = dict(ent)
    out["start"] = ns
    out["end"] = ne
    out["canonical_name"] = text[ns:ne]
    return out


def build_re_examples(
    case: dict[str, Any],
    entities: Sequence[dict[str, Any]] | None = None,
    *,
    is_train: bool = False,
    neg_ratio: float = 2.0,
    seed: int = 42,
    noisy_span_aug: bool = True,
    span_jitter_prob: float = 0.30,
    noisy_neg_ratio: float = 0.35,
    max_located_in_char_dist: int = DEFAULT_MAX_LOCATED_IN_CHAR_DIST,
) -> list[dict[str, Any]]:
    """Sinh tập cặp ứng viên hợp lệ theo RELATION_PAIRS kèm nhãn 38 lớp (hỗ trợ lọc khoảng cách LOCATED_IN & Hard Negatives)."""
    text = case["text"]
    ent_list = list(entities) if entities is not None else list(case.get("entities", []))
    by_id: dict[str, dict[str, Any]] = {}
    for idx, ent in enumerate(ent_list, 1):
        lid = ent.get("local_id") or f"e{idx}"
        item = dict(ent)
        item["local_id"] = lid
        by_id[lid] = item

    gold_rel_map: dict[tuple[str, str], str] = {}
    gold_by_lid = {
        (e.get("local_id") or f"e{i}"): e for i, e in enumerate(case.get("entities", []), 1)
    }
    ent_by_span = {
        (e["entity_type"], e["start"], e["end"]): lid for lid, e in by_id.items()
    }
    for rel in case.get("relations", []):
        h_id = rel["head_local_id"]
        t_id = rel["tail_local_id"]
        if (h_id not in by_id or t_id not in by_id) and h_id in gold_by_lid and t_id in gold_by_lid:
            gh = gold_by_lid[h_id]
            gt = gold_by_lid[t_id]
            h_id = ent_by_span.get((gh["entity_type"], gh["start"], gh["end"]), h_id)
            t_id = ent_by_span.get((gt["entity_type"], gt["start"], gt["end"]), t_id)
        if h_id in by_id and t_id in by_id:
            gold_rel_map[(h_id, t_id)] = format_re_label(rel)

    positives: list[dict[str, Any]] = []
    negatives: list[dict[str, Any]] = []

    ids = list(by_id.keys())
    for h_id in ids:
        for t_id in ids:
            if h_id == t_id:
                continue
            head = by_id[h_id]
            tail = by_id[t_id]
            if not is_valid_re_candidate_pair(
                text, head, tail, max_located_in_char_dist=max_located_in_char_dist
            ):
                continue
            label = gold_rel_map.get((h_id, t_id), "NO_RELATION")
            if label != "NO_RELATION":
                rtype, _, _ = parse_re_label(label)
                if (head["entity_type"], tail["entity_type"]) not in RELATION_PAIRS.get(rtype, ()):
                    continue
            example = {
                "case_id": case["case_id"],
                "head_local_id": h_id,
                "tail_local_id": t_id,
                "head": head,
                "tail": tail,
                "marked_text": render_typed_marker_text(text, head, tail),
                "label": label,
                "label_id": RE_LABEL_TO_ID[label],
            }
            if label == "NO_RELATION":
                negatives.append(example)
            else:
                positives.append(example)

    rng = random.Random(f"{seed}:{case['case_id']}")
    if is_train and neg_ratio > 0 and negatives:
        max_neg = max(len(positives), int(round(max(1, len(positives)) * neg_ratio)))
        if len(negatives) > max_neg:
            # Ưu tiên 50% Hard Negatives: cặp (Place, Place) gần nhau hoặc cặp đồng xuất hiện <= 100 ký tự
            hard_negs: list[dict[str, Any]] = []
            easy_negs: list[dict[str, Any]] = []
            for ex in negatives:
                h, t = ex["head"], ex["tail"]
                gap = max(0, max(int(h["start"]), int(t["start"])) - min(int(h["end"]), int(t["end"])))
                if (h["entity_type"] == "Place" and t["entity_type"] == "Place") or gap <= 100:
                    hard_negs.append(ex)
                else:
                    easy_negs.append(ex)
            n_hard_target = min(len(hard_negs), max(1, max_neg // 2))
            chosen_hard = rng.sample(hard_negs, n_hard_target) if n_hard_target > 0 else []
            rem_slots = max_neg - len(chosen_hard)
            if len(easy_negs) >= rem_slots:
                chosen_easy = rng.sample(easy_negs, rem_slots)
            else:
                chosen_easy = list(easy_negs)
                extra_need = rem_slots - len(chosen_easy)
                chosen_hard_ids = {(x["head_local_id"], x["tail_local_id"]) for x in chosen_hard}
                leftover_hard = [x for x in hard_negs if (x["head_local_id"], x["tail_local_id"]) not in chosen_hard_ids]
                if extra_need > 0 and leftover_hard:
                    chosen_hard.extend(rng.sample(leftover_hard, min(extra_need, len(leftover_hard))))
            negatives = chosen_hard + chosen_easy

    # Strategy 5 (V6): Noisy / Predicted Span Augmentation giảm Exposure Bias
    if is_train and noisy_span_aug and positives:
        tokens = tokenize_with_offsets(text)
        aug_positives: list[dict[str, Any]] = []
        for pos_ex in positives:
            if rng.random() < span_jitter_prob:
                j_head = _jitter_entity_span(text, pos_ex["head"], tokens, rng)
                j_tail = _jitter_entity_span(text, pos_ex["tail"], tokens, rng)
                if (j_head["start"], j_head["end"]) != (pos_ex["head"]["start"], pos_ex["head"]["end"]) or (
                    j_tail["start"],
                    j_tail["end"],
                ) != (pos_ex["tail"]["start"], pos_ex["tail"]["end"]):
                    aug_positives.append({
                        **pos_ex,
                        "head": j_head,
                        "tail": j_tail,
                        "marked_text": render_typed_marker_text(text, j_head, j_tail),
                    })
        positives.extend(aug_positives)

        if negatives and noisy_neg_ratio > 0:
            n_noisy_neg = min(len(negatives), max(1, int(round(len(positives) * noisy_neg_ratio))))
            for neg_ex in rng.sample(negatives, n_noisy_neg):
                j_head = _jitter_entity_span(text, neg_ex["head"], tokens, rng)
                negatives.append({
                    **neg_ex,
                    "head": j_head,
                    "marked_text": render_typed_marker_text(text, j_head, neg_ex["tail"]),
                })

    combined = positives + negatives
    if is_train:
        rng_shuf = random.Random(f"{seed}:shuffle:{case['case_id']}")
        rng_shuf.shuffle(combined)
    return combined


def build_extraction_payload(
    text: str,
    entities: Sequence[dict[str, Any]],
    relation_predictions: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Chuyển dự đoán NER + RE sang payload chuẩn schema ExtractionResult."""
    ent_by_id = {e["local_id"]: e for e in entities}
    formatted_entities = []
    for ent in entities:
        start, end = int(ent["start"]), int(ent["end"])
        quote = text[start:end]
        formatted_entities.append({
            "local_id": ent["local_id"],
            "entity_type": ent["entity_type"],
            "canonical_name": {
                "value": quote,
                "quote": quote,
                "start": start,
                "end": end,
            },
            "verification_status": "DRAFT",
            "aliases": [{
                "alias_name": quote,
                "alias_type": "canonical",
                "quote": quote,
                "start": start,
                "end": end,
            }],
        })

    best_rels: dict[tuple[str, str, str], dict[str, Any]] = {}
    for pred in relation_predictions:
        label = pred["label"]
        if label == "NO_RELATION":
            continue
        h_id = pred["head_local_id"]
        t_id = pred["tail_local_id"]
        head = ent_by_id.get(h_id)
        tail = ent_by_id.get(t_id)
        if head is None or tail is None:
            continue
        rtype, role, place_role = parse_re_label(label)
        if (head["entity_type"], tail["entity_type"]) not in RELATION_PAIRS.get(rtype, ()):
            continue
        if rtype == "FAMILY_RELATION" and role not in FAMILY_ROLES:
            continue
        if rtype == "RESIDED_AT" and place_role not in PLACE_ROLES:
            continue
        q_start = min(int(head["start"]), int(tail["start"]))
        q_end = max(int(head["end"]), int(tail["end"]))
        quote = text[q_start:q_end]
        row: dict[str, Any] = {
            "head_local_id": h_id,
            "relation_type": rtype,
            "tail_local_id": t_id,
            "quote": quote,
            "start": q_start,
            "end": q_end,
        }
        if role is not None:
            row["role"] = role
        if place_role is not None:
            row["place_role"] = place_role

        key = (h_id, rtype, t_id)
        conf = float(pred.get("confidence", 1.0))
        prev = best_rels.get(key)
        if prev is None or conf > prev["_conf"]:
            row["_conf"] = conf
            best_rels[key] = row

    formatted_relations = []
    for row in best_rels.values():
        row_clean = {k: v for k, v in row.items() if k != "_conf"}
        formatted_relations.append(row_clean)

    return {"entities": formatted_entities, "relations": formatted_relations}


def evaluate_span_recovery(cases: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Đo trần khôi phục thực thể (Oracle Recall Ceiling) của BIO phẳng vs Dual-Layer BIO."""
    total_gold = 0
    flat_recovered = 0
    dual_recovered = 0
    flat_mismatches = 0
    dual_mismatches = 0

    for case in cases:
        text = case["text"]
        gold_set = {(e["entity_type"], e["start"], e["end"]) for e in case.get("entities", [])}
        total_gold += len(gold_set)

        enc = encode_dual_layer_bio(case)
        flat_mismatches += enc["flat_boundary_mismatches"]
        dual_mismatches += enc["boundary_mismatches"]

        flat_dec = decode_bio_sequence(text, enc["tokens"], enc["flat_tags"])
        flat_set = {(e["entity_type"], e["start"], e["end"]) for e in flat_dec}
        flat_recovered += len(gold_set & flat_set)

        dual_dec = decode_dual_layer_bio(text, enc["tokens"], enc["atomic_tags"], enc["composite_tags"])
        dual_set = {(e["entity_type"], e["start"], e["end"]) for e in dual_dec}
        dual_recovered += len(gold_set & dual_set)

    return {
        "cases": len(cases),
        "total_gold_entities": total_gold,
        "flat_bio_recovered": flat_recovered,
        "flat_bio_recall_ceiling": flat_recovered / total_gold if total_gold else 1.0,
        "dual_layer_recovered": dual_recovered,
        "dual_layer_recall_ceiling": dual_recovered / total_gold if total_gold else 1.0,
        "flat_boundary_mismatches": flat_mismatches,
        "dual_boundary_mismatches": dual_mismatches,
    }
