# -*- coding: utf-8 -*-
"""Phân loại chú thích cuối trang và sinh đoạn định nghĩa.

Loại chú thích:
- place: địa danh nay thuộc / nay là / ở địa phận ... → đoạn định nghĩa,
  có quan hệ LOCATED_IN đề xuất khi chú có "thuộc" hoặc "ở địa phận".
- gloss: giải nghĩa từ, chức quan, người, vật → đoạn định nghĩa, không quan hệ.
- alias: chỉ người hoặc triều ("Triều Nguyễn.", "Chỉ Triệu Đà.") → chỉ chèn
  cạnh chữ để xác định chủ thể, không sinh đoạn định nghĩa.
- cross_reference: "Xem ..." → không chèn, không sinh đoạn.
- edition: ghi chú bản in, bản dịch → chỉ chèn.

Quan hệ chỉ là đề xuất DRAFT, hoặc FLAGGED khi chữ được chú không phải tên
riêng. Không cấp mã mờ.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

KINDS_WITH_DEFINITION = frozenset({"place", "gloss"})

_CROSS = re.compile(r"(?i)^xem\b")
_EDITION = re.compile(
    r"(?i)^(?:sách cương mục in|bản in|có bản|có sách|nguyên văn|đây là dịch|đây theo|"
    r"phần cương trong nguyên văn|trong .{0,60}\b(?:còn thêm|chép)\b)"
)
_PLACE = re.compile(
    r"(?i)(?:^(?:nay|hiện nay)\b|\b(?:nay|bây giờ|hiện nay),?\s+(?:thuộc|là|ở|gồm)\b|"
    r"\bở địa phận\b|^gồm các (?:tỉnh|huyện|phủ|châu)\b)"
)
_ALIAS = re.compile(r"(?i)^(?:chỉ|tức|tức là|triều|miếu hiệu|có âm|cũng đọc)\b")
_LOCATED = re.compile(r"(?i)\b(?:nay\s+|hiện nay,?\s+)?(?:thuộc|ở (?:trong )?địa phận)\s+")
_ADMIN = re.compile(
    r"(?i)^(?:(?:vùng đất|vùng|đất|địa phận|thành phố|thị xã|thị trấn|tỉnh|huyện|phủ|xã|"
    r"quận|châu|làng|đạo|trấn|thôn|phường)\s+)+"
)
_BREAK = re.compile(r"[,.;:()\[\]\"“”!?]")
_WORD = re.compile(r"[\w\-]+")
_LANDMARK = frozenset({"núi", "sông", "đền", "chùa", "thành", "đầm", "hồ", "động", "bến", "cửa", "đảo"})
_BRIDGE = frozenset({"nhà"})


@dataclass
class Footnote:
    page: int
    number: int
    text: str
    anchor: str = ""
    anchor_is_name: bool = False
    anchor_outer: str = ""
    kind: str = ""
    inlined: bool = True
    matched: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ProposedRelation:
    head: str
    relation_type: str
    tail: str
    quote: str
    start: int
    end: int
    verification_status: str
    note: str = ""
    head_type: str = "Place"
    tail_type: str = "Place"


@dataclass
class Definition:
    text: str
    anchor: str
    note_kind: str
    page: int
    note_number: int
    inline: str
    relations: list[ProposedRelation] = field(default_factory=list)


def _is_upper(token: str) -> bool:
    return bool(token) and token[0].isupper()


def looks_like_name(phrase: str) -> bool:
    words = [word for word in phrase.split() if word != "-"]
    return 0 < len(words) <= 5 and all(_is_upper(word) for word in words)


def classify(text: str) -> str:
    body = text.strip()
    if _CROSS.match(body):
        return "cross_reference"
    if _EDITION.match(body):
        return "edition"
    if _PLACE.search(body):
        return "place"
    words = body.rstrip(" .;").split()
    if _ALIAS.match(body) and len(words) <= 12:
        return "alias"
    if 0 < len(words) <= 4 and _is_upper(words[0]) and sum(_is_upper(w) for w in words) * 2 >= len(words):
        return "alias"
    return "gloss"


def inline_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text.strip())
    text = re.sub(r" +([,;:.!?])", r"\1", text)
    return text.rstrip(" .;,")


def extract_anchor(before: str) -> tuple[str, bool]:
    """Cụm chữ ngay trước số chú thích. Trả (anchor, có phải tên riêng)."""
    tail = _BREAK.split(before.rstrip().rstrip(")\"”’").rstrip())[-1]
    tokens = _WORD.findall(tail)
    picked: list[str] = []
    lower_tail = 0
    has_upper = False
    rest = len(tokens)
    for index in range(len(tokens) - 1, -1, -1):
        token = tokens[index]
        if has_upper and token.lower() in _BRIDGE and index and _is_upper(tokens[index - 1]):
            picked.append(token)
            rest -= 1
            continue
        if _is_upper(token):
            picked.append(token)
            has_upper = True
            rest -= 1
            continue
        if not has_upper and lower_tail < 2:
            picked.append(token)
            lower_tail += 1
            rest -= 1
            continue
        break
    if not picked:
        return "", False
    if has_upper:
        if rest and tokens[rest - 1].lower() in _LANDMARK:
            picked.append(tokens[rest - 1])
    return " ".join(reversed(picked)), has_upper


def outer_anchor(before: str) -> str:
    """Số đứng sau ngoặc, "Kinh Bắc (nay là Bắc Ninh)²": tên đứng trước ngoặc."""
    text = before.rstrip()
    if not text.endswith(")"):
        return ""
    depth = 0
    for index in range(len(text) - 1, -1, -1):
        if text[index] == ")":
            depth += 1
        elif text[index] == "(":
            depth -= 1
            if depth == 0:
                anchor, is_name = extract_anchor(text[:index])
                return anchor if is_name else ""
    return ""


def _self_subject(body: str) -> str:
    """Chú thích tự nêu chủ thể: "Sơn Nam nay gồm ...", "Tiên Du nay thuộc ..."."""
    if re.match(r"(?i)^(?:hiện nay|bây giờ|nay)\b", body):
        return ""
    match = re.match(r"^(.{2,40}?)\s*,?\s+(?:nay|hiện nay|bây giờ)\b", body)
    if not match:
        return ""
    phrase = _ADMIN.sub("", match.group(1)).strip(" ,")
    return phrase if looks_like_name(phrase) else ""


def _clean_place(phrase: str) -> str:
    phrase = re.sub(r"\([^)]*\)", "", phrase).strip(" .;,")
    phrase = _ADMIN.sub("", phrase).strip(" .;,")
    return phrase if looks_like_name(phrase) else ""


def _note_subject(prefix: str) -> str:
    prefix = re.sub(r"(?i)^(?:hiện nay|bây giờ|nay)\s*,?\s*", "", prefix.strip())
    prefix = re.sub(r"(?i)\s*,?\s*(?:nay|hiện nay|bây giờ)$", "", prefix).strip(" ,")
    return _clean_place(prefix) if prefix else ""


def located_in(definition_text: str, note_offset: int, anchor: str, anchor_is_name: bool) -> list[ProposedRelation]:
    """Quan hệ LOCATED_IN từ phần chú thích nằm ở definition_text[note_offset:]."""
    note = definition_text[note_offset:]
    match = _LOCATED.search(note)
    if not match or len(note[:match.start()].split()) > 6:
        return []
    subject = _note_subject(note[:match.start()])
    if subject:
        head, head_start, certain, reason = subject, note_offset + note.index(subject), True, ""
    elif anchor:
        head, head_start, certain = anchor, definition_text.index(anchor), anchor_is_name
        reason = "" if anchor_is_name else "chữ được chú không phải tên riêng"
    else:
        return []
    rest_start = note_offset + match.end()
    rest = definition_text[rest_start:]
    stop = re.search(r"[;.(]|\s+(?:và|hoặc)\s+", rest)
    region = rest[:stop.start()] if stop else rest
    tails: list[tuple[str, int, int]] = []
    cursor = 0
    for part in region.split(","):
        name = _clean_place(part)
        if name:
            local = region.index(name, cursor)
            tails.append((name, rest_start + local, rest_start + local + len(name)))
        cursor += len(part) + 1
    relations: list[ProposedRelation] = []
    previous_name, previous_start = head, head_start
    for name, start, end in tails:
        if name == previous_name:
            continue
        quote = definition_text[previous_start:end]
        relations.append(ProposedRelation(
            head=previous_name,
            relation_type="LOCATED_IN",
            tail=name,
            quote=quote,
            start=previous_start,
            end=end,
            verification_status="DRAFT" if certain else "FLAGGED",
            note=reason,
        ))
        previous_name, previous_start = name, start
    return relations


def build_definition(note: Footnote) -> Definition | None:
    if note.kind not in KINDS_WITH_DEFINITION:
        return None
    body = inline_text(note.text)
    anchor = note.anchor.strip()
    anchor_is_name = note.anchor_is_name
    subject = ""
    if note.kind == "place":
        located = _LOCATED.search(body)
        subject = _self_subject(body)
        if not subject and located and len(body[:located.start()].split()) <= 6:
            subject = _note_subject(body[:located.start()])
    if subject:
        anchor, anchor_is_name = subject, True
    elif note.kind == "place" and note.anchor_outer and not _LOCATED.search(body):
        anchor, anchor_is_name = note.anchor_outer, True
    lead = anchor + ": " if anchor and not body.startswith(anchor) else ""
    text = lead + body + "."
    relations: list[ProposedRelation] = []
    if note.kind == "place":
        relations = located_in(text, len(lead), anchor, anchor_is_name)
        if not note.matched:
            for relation in relations:
                relation.verification_status = "FLAGGED"
                relation.note = "không tìm thấy số chú thích trong thân bài"
    return Definition(
        text=text,
        anchor=anchor,
        note_kind=note.kind,
        page=note.page,
        note_number=note.number,
        inline=body,
        relations=relations,
    )
