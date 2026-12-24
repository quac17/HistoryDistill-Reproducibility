# -*- coding: utf-8 -*-
"""Tầng 1 Luồng 2 (F2_ver1): Bộ phân tích truy vấn lịch sử dựa trên từ điển (0-LLM, < 2 ms).

Thiết kế theo Hasibi, Balog & Bratsberg (ACM ICTIR 2015):
- KHÔNG chạy PhoBERT NER/RE lên chuỗi truy vấn ngắn (tránh lệch phân bố).
- Chuẩn hóa đồng thời bản có dấu (NFC) và không dấu (`unaccent_text`).
- Tách 4 nhóm modifier: tiền tố chức vị (`thượng hoàng`, `thái sư`...), mốc năm/triều đại/số thứ tự,
  gợi ý loại thực thể, và ý định quan hệ trong 28 quan hệ đóng.
- Hỗ trợ sinh dị bản kỵ húy sử học Việt Nam (`Tông <-> Tôn`) và chuẩn hóa dấu gạch nối (`Thái-tông <-> Thái Tông`).
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any

# Tiền tố chức vị / danh xưng (đồng bộ với ref_deixis_lexicon & resolve_service)
TITLE_PREFIXES: tuple[str, ...] = (
    "thái thượng hoàng",
    "thượng hoàng",
    "hoàng thái hậu",
    "thái hậu",
    "hoàng đế",
    "đại nguyên soái",
    "hưng đạo đại vương",
    "hưng đạo vương",
    "quốc công tiết chế",
    "bình định vương",
    "tiết chế",
    "quốc công",
    "thái sư",
    "thái úy",
    "thái bảo",
    "đại tướng",
    "tướng quân",
    "hoàng tử",
    "công chúa",
    "nhà vua",
    "đức vua",
    "vua",
    "chúa",
    "tướng",
)

# Bản đồ triều đại -> khoảng năm dương lịch để lọc/giải nhập nhằng niên đại
DYNASTY_YEAR_RANGES: dict[str, tuple[int, int]] = {
    "tien ly": (544, 602),
    "nha tien ly": (544, 602),
    "nha ngo": (939, 965),
    "thoi ngo": (939, 965),
    "nha dinh": (968, 980),
    "thoi dinh": (968, 980),
    "tien le": (980, 1009),
    "nha tien le": (980, 1009),
    "nha ly": (1009, 1225),
    "thoi ly": (1009, 1225),
    "trieu ly": (1009, 1225),
    "nha tran": (1226, 1400),
    "thoi tran": (1226, 1400),
    "trieu tran": (1226, 1400),
    "nha ho": (1400, 1407),
    "thoi ho": (1400, 1407),
    "nha hau le": (1428, 1789),
    "le so": (1428, 1527),
    "nha le so": (1428, 1527),
    "thoi le so": (1428, 1527),
    "trieu le so": (1428, 1527),
    "nha le": (1428, 1789),
    "nha mac": (1527, 1592),
    "tay son": (1778, 1802),
    "nha nguyen": (1802, 1945),
    "thoi nguyen": (1802, 1945),
}

ROMAN_CENTURIES: dict[str, int] = {
    "ix": 9, "x": 10, "xi": 11, "xii": 12, "xiii": 13,
    "xiv": 14, "xv": 15, "xvi": 16, "xvii": 17, "xviii": 18, "xix": 19, "xx": 20,
}

# Từ khóa gợi ý loại thực thể (không ép cứng, dùng hỗ trợ xếp hạng & lọc khi mơ hồ)
TYPE_HINT_CUES: dict[str, tuple[str, ...]] = {
    "Event": ("tran ", "khoi nghia ", "khang chien ", "chien thang ", "chien dich ", "hoi nghi ", "cuoc "),
    "Place": ("song ", "thanh ", "chau ", "huyen ", "tinh ", "nui ", "cua bien ", "lang ", "phu ", "kinh do "),
    "Group": ("nha ", "trieu ", "quan ", "nuoc ", "nghia quan "),
    "Artifact": ("bia ", "van mieu", "chua ", "den ", "chuc thu", "hich ", "cao "),
    "Source": ("toan thu", "cuong muc", "thuc luc", "su luoc", "chi luoc", "thong su", "u linh", "chich quai", "sach giao khoa", "sgk"),
}

# Ánh xạ từ khóa câu hỏi -> nhóm quan hệ đích trong 28 quan hệ đóng
RELATION_INTENT_CUES: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    (("chi huy", "thong linh", "cam quan", "lanh dao", "tong chi huy", "doc suat"), ("COMMANDED", "PARTICIPATED_IN")),
    (("tham gia", "tham chien", "du tran", "co mat"), ("PARTICIPATED_IN", "COMMANDED")),
    (("danh ai", "doi dau", "chong lai", "chong quan", "xam luoc", "bi danh"), ("OPPOSED_IN", "RIVAL_OF", "REBELLED_AGAINST")),
    (("o dau", "dien ra tai", "dia diem", "thuoc tinh", "thuoc chau", "nam o"), ("TOOK_PLACE_AT", "LOCATED_IN", "RESIDED_AT")),
    (("nam nao", "khi nao", "bao gio", "thoi gian nao", "vao nam"), ("OCCURRED_DURING",)),
    (("lap ra", "sang lap", "lap nen", "dung nen", "lap nha", "thanh lap"), ("FOUNDED", "RULED")),
    (("tri vi", "len ngoi", "cai tri", "lam vua"), ("RULED", "SUCCEEDED")),
    (("kinh do", "dong do", "doi do"), ("CAPITAL_OF",)),
    (("tac gia", "ai viet", "bien soan", "soan thao", "sang tac", "chep sach"), ("AUTHORED",)),
    (("cha cua", "me cua", "con cua", "vo cua", "anh em", "gia toc", "con trai"), ("FAMILY_RELATION",)),
    (("ke sach", "chien thuat", "muu ke", "chien luoc"), ("EMPLOYED_STRATEGY",)),
    (("phuc vu", "lam quan", "giup ", "duoi truong", "phu ta"), ("SERVED_IN", "MEMBER_OF", "GOVERNED")),
    (("noi day", "khoi nghia chong", "chong trieu"), ("REBELLED_AGAINST", "OPPOSED_IN")),
    (("anh huong", "tu tuong", "ke thua"), ("INFLUENCED_BY", "LEFT_HERITAGE")),
    (("tho ", "tuong niem", "den tho", "ghi cong"), ("COMMEMORATED",)),
    (("que o", "que quan", "sinh o", "cu tru", "mat o"), ("RESIDED_AT",)),
)

QUESTION_WORDS: tuple[str, ...] = (
    "ai ", "nao", "o dau", "khi nao", "bao gio", "vi sao", "tai sao", "nhu the nao",
    "nhung ai", "cac tuong", "cac tran", "so sanh", "vai tro", "ket qua", "nguyen nhan", "?",
)

ORDINAL_PATTERNS: tuple[tuple[re.Pattern[str], int], ...] = (
    (re.compile(r"\blan\s*(?:thu\s*)?(1|nhat|mot|i)\b"), 1),
    (re.compile(r"\blan\s*(?:thu\s*)?(2|hai|nhi|ii)\b"), 2),
    (re.compile(r"\blan\s*(?:thu\s*)?(3|ba|iii)\b"), 3),
    (re.compile(r"\blan\s*(?:thu\s*)?(4|tu|bon|iv)\b"), 4),
)

# Từ nối / giới từ tiếng Việt cần bỏ khi tính token lõi BM25
VI_STOPWORDS: frozenset[str] = frozenset({
    "la", "cua", "va", "voi", "cho", "trong", "ngoai", "tren", "duoi", "tai", "o",
    "tu", "den", "ve", "bang", "nhu", "the", "nao", "nhung", "cac", "mot", "nhieu",
    "duoc", "bi", "da", "dang", "se", "khong", "co", "nay", "do", "ay", "khi",
    "vao", "ra", "len", "xuong", "lai", "theo", "boi", "vi", "nen", "ma", "thi",
    "hay", "hoac", "giua", "cung", "de", "gio", "ai", "dau", "sao", "gium", "giup",
})


def unaccent_text(text: str) -> str:
    """Chuẩn hóa không dấu tiếng Việt, chuyển gạch nối/dấu câu thành khoảng trắng."""
    if not text:
        return ""
    s = unicodedata.normalize("NFC", str(text)).replace("đ", "d").replace("Đ", "D")
    nkfd = unicodedata.normalize("NFD", s)
    stripped = "".join(ch for ch in nkfd if unicodedata.category(ch) != "Mn")
    cleaned = re.sub(r"[^\w\s]", " ", stripped.lower())
    return " ".join(cleaned.split())


def norm_accented_text(text: str) -> str:
    """Chuẩn hóa giữ dấu tiếng Việt (NFC, chữ thường, chuyển dấu gạch nối thành khoảng trắng)."""
    if not text:
        return ""
    s = unicodedata.normalize("NFC", str(text)).lower()
    s = re.sub(r"[-–—_/]+", " ", s)
    s = re.sub(r"[^\w\sÀ-ỹà-ỹ]", " ", s)
    return " ".join(s.split())


def generate_taboo_variants(name: str) -> list[str]:
    """Sinh các dị bản kỵ húy sử học hợp lệ (Tông <-> Tôn trên miếu hiệu triều Nguyễn)."""
    out: list[str] = []
    nfc = unicodedata.normalize("NFC", str(name or "")).strip()
    if not nfc:
        return out
    if re.search(r"\bTông\b", nfc):
        out.append(re.sub(r"\bTông\b", "Tôn", nfc))
    elif re.search(r"\bTôn\b", nfc):
        out.append(re.sub(r"\bTôn\b", "Tông", nfc))
    if re.search(r"\btông\b", nfc):
        out.append(re.sub(r"\btông\b", "tôn", nfc))
    elif re.search(r"\btôn\b", nfc):
        out.append(re.sub(r"\btôn\b", "tông", nfc))
    if "-" in nfc:
        out.append(re.sub(r"\s*-\s*", " ", nfc))
    return list(dict.fromkeys(v for v in out if v != nfc))


def is_taboo_tontong_pair(a: str, b: str) -> bool:
    """Kiểm tra 2 chuỗi chỉ khác nhau ở quy luật kỵ húy Tông <-> Tôn."""
    ua, ub = unaccent_text(a), unaccent_text(b)
    if ua == ub:
        return False
    return (
        re.sub(r"\bton\b", "tong", ua) == re.sub(r"\bton\b", "tong", ub)
        and ("ton" in ua.split() or "ton" in ub.split())
        and ("tong" in ua.split() or "tong" in ub.split())
    )


@dataclass(frozen=True)
class ParsedQuery:
    raw_query: str
    norm_accented: str
    norm_unaccent: str
    query_kind: str  # SHORT_ENTITY | NATURAL_QUESTION
    core_accented: str
    core_unaccent: str
    title_modifiers: tuple[str, ...] = field(default_factory=tuple)
    years: tuple[int, ...] = field(default_factory=tuple)
    year_range: tuple[int, int] | None = None
    dynasty_hint: str | None = None
    ordinal_hint: int | None = None
    type_hints: tuple[str, ...] = field(default_factory=tuple)
    relation_intents: tuple[str, ...] = field(default_factory=tuple)
    content_tokens_unaccent: tuple[str, ...] = field(default_factory=tuple)
    content_tokens_accented: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_query": self.raw_query,
            "query_kind": self.query_kind,
            "core_query": self.core_accented,
            "core_unaccent": self.core_unaccent,
            "title_modifiers": list(self.title_modifiers),
            "temporal_constraints": {
                "years": list(self.years),
                "year_range": list(self.year_range) if self.year_range else None,
                "dynasty_hint": self.dynasty_hint,
                "ordinal_hint": self.ordinal_hint,
            },
            "type_hints": list(self.type_hints),
            "relation_intents": list(self.relation_intents),
        }


def parse_query(raw_query: str) -> ParsedQuery:
    """Phân tích truy vấn người dùng thành cấu trúc có kiểm soát (0-LLM)."""
    raw = unicodedata.normalize("NFC", str(raw_query or "")).strip()
    acc = norm_accented_text(raw)
    unacc = unaccent_text(raw)

    # 1. Bắt năm dương lịch, thế kỷ, triều đại và số thứ tự
    years = tuple(sorted({int(m) for m in re.findall(r"\b(9\d{2}|1[0-9]{3})\b", unacc)}))
    year_range: tuple[int, int] | None = None
    dynasty_hint: str | None = None

    if years:
        year_range = (min(years), max(years))
    else:
        cm = re.search(r"\bthe ky\s+(x{0,2}(?:ix|iv|v?i{0,3})|\d{1,2})\b", unacc)
        if cm:
            tok = cm.group(1)
            c_num = int(tok) if tok.isdigit() else ROMAN_CENTURIES.get(tok)
            if c_num and 1 <= c_num <= 21:
                year_range = ((c_num - 1) * 100 + 1, c_num * 100)

    # Kiểm tra gợi ý triều đại (ưu tiên cụm dài nhất: "nha tien ly" trước "nha ly")
    for dkey in sorted(DYNASTY_YEAR_RANGES.keys(), key=len, reverse=True):
        if re.search(rf"\b{re.escape(dkey)}\b", unacc):
            dynasty_hint = dkey
            if year_range is None:
                year_range = DYNASTY_YEAR_RANGES[dkey]
            break

    ordinal_hint: int | None = None
    for pat, val in ORDINAL_PATTERNS:
        if pat.search(unacc):
            ordinal_hint = val
            break

    # 2. Tách tiền tố chức vị ở đầu chuỗi (chỉ tách khi phần còn lại >= 2 từ để giữ "vua"/"thượng hoàng" độc lập)
    title_mods: list[str] = []
    core_acc = acc
    core_unacc = unacc
    for pref in sorted(TITLE_PREFIXES, key=len, reverse=True):
        p_acc = norm_accented_text(pref)
        p_unacc = unaccent_text(pref)
        if core_unacc.startswith(p_unacc + " "):
            rem_unacc = core_unacc[len(p_unacc) + 1:].strip()
            if len(rem_unacc.split()) >= 2:
                title_mods.append(pref)
                core_unacc = rem_unacc
                if core_acc.startswith(p_acc + " "):
                    core_acc = core_acc[len(p_acc) + 1:].strip()
                else:
                    # Trường hợp người dùng gõ không dấu toàn bộ
                    core_acc = rem_unacc
                break

    # Loại bỏ hậu tố năm ("trận bạch đằng 1288" -> core "trận bạch đằng" để khớp alias sạch)
    core_acc_clean = re.sub(r"\b(?:nam\s+|năm\s+)?(?:9\d{2}|1[0-9]{3})\b", " ", core_acc)
    core_acc_clean = " ".join(core_acc_clean.split()) or core_acc
    core_unacc_clean = re.sub(r"\b(?:nam\s+)?(?:9\d{2}|1[0-9]{3})\b", " ", core_unacc)
    core_unacc_clean = " ".join(core_unacc_clean.split()) or core_unacc

    # 3. Gợi ý loại thực thể & ý định quan hệ
    padded_u = f" {unacc} "
    type_hints = tuple(
        et for et, cues in TYPE_HINT_CUES.items()
        if any((c in unacc) if not c.endswith(" ") else (f" {c}" in padded_u) for c in cues)
    )
    rel_intents_list: list[str] = []
    for cues, rtypes in RELATION_INTENT_CUES:
        if any(re.search(rf"\b{re.escape(cue.strip())}\b", unacc) for cue in cues):
            for rt in rtypes:
                if rt not in rel_intents_list:
                    rel_intents_list.append(rt)
    if re.search(r"\bthủ đô\b", acc) and "CAPITAL_OF" not in rel_intents_list:
        rel_intents_list.append("CAPITAL_OF")

    # 4. Phân loại SHORT_ENTITY vs NATURAL_QUESTION (dùng biên từ \b để không khớp nhầm "ai" trong "thái"/"đại")
    is_question = (
        "?" in raw
        or bool(rel_intents_list)
        or any(
            re.search(rf"\b{re.escape(qw.strip())}\b", unacc)
            for qw in QUESTION_WORDS
            if qw != "?"
        )
        or len(unacc.split()) >= 7
    )
    query_kind = "NATURAL_QUESTION" if is_question else "SHORT_ENTITY"

    toks_u = tuple(t for t in unacc.split() if len(t) >= 2 and t not in VI_STOPWORDS)
    toks_a = tuple(t for t in acc.split() if len(t) >= 2 and unaccent_text(t) not in VI_STOPWORDS)

    return ParsedQuery(
        raw_query=raw,
        norm_accented=acc,
        norm_unaccent=unacc,
        query_kind=query_kind,
        core_accented=core_acc_clean,
        core_unaccent=core_unacc_clean,
        title_modifiers=tuple(title_mods),
        years=years,
        year_range=year_range,
        dynasty_hint=dynasty_hint,
        ordinal_hint=ordinal_hint,
        type_hints=type_hints,
        relation_intents=tuple(rel_intents_list),
        content_tokens_unaccent=toks_u,
        content_tokens_accented=toks_a,
    )
