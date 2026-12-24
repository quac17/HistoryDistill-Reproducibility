# -*- coding: utf-8 -*-
"""Giải đại từ, từ chỉ trỏ và tước hiệu theo lớp Standoff Mention/Coreference Layer.

Thiết kế:
- Không bao giờ cấp mã mờ `entity_id` và không tạo nút trung gian cho từ chỉ trỏ trên Neo4j.
- Duy trì bộ đệm tiêu điểm trượt `SALIENCE_WINDOW = 3` câu (Centering Theory) thay vì xóa trắng
  sau 1 câu không chứa tên riêng.
- Áp dụng luật `TITLE_ATTACHED_GUARD`: không đánh cờ `FLAGGED` cho tước hiệu đứng liền ngay trước
  tên riêng (vd: "Vua Trần Nhân Tông", "Hưng Đạo Đại Vương Trần Quốc Tuấn") đồng thời ghi nhận
  ánh xạ `tước hiệu -> tên riêng` cho các câu và đoạn kế tiếp.
- Hỗ trợ giải xuyên đoạn (`context_envelope.carried_salient_entities`) và tra vua đương triều
  theo niên hiệu (`context_envelope.time_context.reigning_monarch`). Ca chưa đủ chắc giữ `FLAGGED`.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from pipeline.chunking import CARRIED_SALIENT_LIMIT, sentence_spans

ROOT = Path(__file__).resolve().parents[1]
DEIXIS_PATH = ROOT / "data" / "init_deixis.json"

SALIENCE_WINDOW = 3

_CAP_WORD = (
    r"[A-ZĐÀÁẠẢÃÂẦẤẬẨẪĂẰẮẶẲẴÈÉẸẺẼÊỀẾỆỂỄÌÍỊỈĨÒÓỌỎÕÔỒỐỘỔỖƠỜỚỢỞỠÙÚỤỦŨƯỪỨỰỬỮỲÝỴỶỸ]"
    r"[a-zàáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]+"
)
_PERSON = re.compile(rf"(?<![\w])({_CAP_WORD}(?:\s+{_CAP_WORD}){{1,3}})")
_FOLLOWING_PROPER_NAME = re.compile(rf"^\s+({_CAP_WORD}(?:\s+{_CAP_WORD}){{1,3}})")
_PRECEDING_PROPER_MOD = re.compile(rf"({_CAP_WORD}(?:\s+{_CAP_WORD}){{0,2}})\s+$")

_PLACE = re.compile(
    r"(?i)(?:tại|ở|trên)\s+([^,\.!?…]{2,80})"
)
_TIME = re.compile(
    r"(?i)(?:năm\s+[^,\.!?…]{1,40}|tháng\s+[^,\.!?…]{1,40}|"
    r"niên hiệu\s+[^,\.!?…]{1,40}|mùa\s+(?:xuân|hạ|thu|đông)(?:\s+năm\s+[^,\.!?…]{1,20})?)"
)
_IMPLICIT = re.compile(r"(?i)^(?:sai|truyền|hạ lệnh|cho|đem|bèn)\b")
_SKIP_NAMES = {
    "Năm Mậu", "Năm Sau", "Tháng Giêng", "Mùa Xuân", "Mùa Hạ", "Mùa Thu", "Mùa Đông",
    "Nhà Trần", "Nhà Lý", "Nhà Lê", "Nhà Nguyễn", "Nhà Ngô", "Nhà Đinh", "Nhà Hồ",
    "Quân Nguyên", "Quân Minh", "Quân Tống", "Quân Thanh", "Đại Việt", "Thăng Long",
}
_MONARCH_TITLES = frozenset({
    "vua", "nhà vua", "hoàng đế", "hoàng thượng", "bệ hạ",
})

_KIND_BY_CLASS = {
    "person_pronoun": "person",
    "title": "title",
    "place_deixis": "place",
    "time_deixis": "time",
}


def _rows_from_json() -> list[dict[str, Any]]:
    payload = json.loads(DEIXIS_PATH.read_text(encoding="utf-8"))
    return [row for row in payload["terms"] if row.get("is_active", True)]


def _rows_from_postgres() -> list[dict[str, Any]] | None:
    try:
        from api.db import postgres, postgres_ok

        if not postgres_ok():
            return None
        with postgres() as conn:
            rows = conn.execute(
                """
                SELECT term_id, surface, word_class, antecedent_kind,
                       resolution_policy, notes, is_active
                FROM ref_deixis_lexicon
                WHERE is_active = TRUE
                ORDER BY length(surface) DESC, surface
                """
            ).fetchall()
        return [dict(row) for row in rows]
    except Exception:
        return None


@lru_cache(maxsize=1)
def load_deixis_lexicon() -> tuple[dict[str, Any], ...]:
    rows = _rows_from_postgres()
    if not rows:
        rows = _rows_from_json()
    return tuple(rows)


def clear_deixis_cache() -> None:
    load_deixis_lexicon.cache_clear()


def _surfaces(word_class: str, policy: str | None = None) -> tuple[str, ...]:
    found = []
    for row in load_deixis_lexicon():
        if row["word_class"] != word_class:
            continue
        if policy is not None and row["resolution_policy"] != policy:
            continue
        found.append(row["surface"])
    return tuple(found)


def _policy_note(surface: str, word_class: str) -> str:
    for row in load_deixis_lexicon():
        if row["surface"].lower() == surface.lower() and row["word_class"] == word_class:
            return row.get("notes") or ""
    return ""


def _sentences(text: str) -> list[tuple[int, str]]:
    return sentence_spans(text)


def _title_set_lower() -> set[str]:
    return {item.lower() for item in _surfaces("title")}


def _strip_leading_titles(name: str, title_lower: set[str]) -> tuple[str, str]:
    """Tách tiền tố tước hiệu đứng đầu tên riêng nếu có, trả về (tước_hiệu, tên_lõi)."""
    low = name.lower()
    for title in sorted(title_lower, key=len, reverse=True):
        if low.startswith(title + " "):
            rest = name[len(title) :].strip()
            if rest and len(rest.split()) >= 2:
                return title, rest
    return "", name


def _names(sentence: str) -> list[str]:
    names = []
    title_lower = _title_set_lower()
    for match in _PERSON.finditer(sentence):
        raw_name = match.group(1).strip()
        if raw_name in _SKIP_NAMES or raw_name.lower() in title_lower:
            continue
        if re.match(r"(?i)^(?:năm|tháng|ngày|mùa|niên|quân|triều|sông|thành|châu|phủ|huyện)\b", raw_name):
            continue
        if re.match(r"(?i)^(?:tại|ở|trên)\b", sentence[max(0, match.start(1) - 12):match.start(1)]):
            continue
        _, core_name = _strip_leading_titles(raw_name, title_lower)
        if core_name in _SKIP_NAMES or core_name.lower() in title_lower:
            continue
        names.append(core_name)
    return list(dict.fromkeys(names))


def _places(sentence: str) -> list[str]:
    found = []
    for match in _PLACE.finditer(sentence):
        phrase = match.group(1).strip()
        if re.match(r"(?i)^(?:đây|nơi đây|chốn này|nơi ấy|nơi đó|chỗ này|chỗ ấy|chỗ đó)\b", phrase):
            continue
        found.append(phrase)
    return found


def _times(sentence: str) -> list[str]:
    found = [match.group(0).strip() for match in _TIME.finditer(sentence)]
    if len(found) > 1:
        return [", ".join(found)]
    return found


def _find_spans(sentence: str, lexicon: tuple[str, ...]) -> list[tuple[int, int, str]]:
    spans = []
    occupied: list[tuple[int, int]] = []
    for phrase in sorted(lexicon, key=len, reverse=True):
        pattern = re.compile(r"(?i)(?<![\w])" + re.escape(phrase) + r"(?![\w])")
        for match in pattern.finditer(sentence):
            span = (match.start(), match.end())
            if any(not (span[1] <= old[0] or span[0] >= old[1]) for old in occupied):
                continue
            occupied.append(span)
            spans.append((match.start(), match.end(), match.group(0)))
    spans.sort()
    return spans


def _one(values: list[str]) -> tuple[str | None, str]:
    unique = list(dict.fromkeys(v for v in values if v))
    if len(unique) == 1:
        return unique[0], "resolved"
    return None, "FLAGGED"


def extract_title_bindings(text: str) -> dict[str, list[str]]:
    """Tìm các cặp `tước hiệu -> tên riêng` đứng liền kề trong đoạn (vd: 'Đại Vương Trần Quốc Tuấn')."""
    bindings: dict[str, list[str]] = {}
    titles = _surfaces("title")
    if not titles:
        return bindings
    for _, sentence in _sentences(text):
        for _, end, surface in _find_spans(sentence, titles):
            m = _FOLLOWING_PROPER_NAME.match(sentence[end:])
            if m:
                target = m.group(1).strip()
                if target not in _SKIP_NAMES:
                    key = surface.lower()
                    bindings.setdefault(key, [])
                    if target not in bindings[key]:
                        bindings[key].append(target)
    return bindings


def resolve_pronouns(
    text: str,
    context_envelope: dict[str, Any] | None = None,
    salience_window: int = SALIENCE_WINDOW,
) -> list[dict]:
    """Giải đại từ/từ chỉ trỏ/tước hiệu trên `core_text` với bộ đệm trượt W=3 câu và ngữ cảnh xuyên đoạn."""
    hits: list[dict] = []
    env = context_envelope or {}
    carried = env.get("carried_salient_entities") or []
    time_meta = env.get("time_context") or {}
    reigning_monarch = (time_meta.get("reigning_monarch") or "").strip() or None

    # Khởi tạo bộ nhớ tiêu điểm từ đoạn trước (nếu có context_envelope)
    carried_persons = [
        item["surface"]
        for item in carried
        if item.get("entity_type") == "Person" and item.get("surface")
    ]
    carried_places = [
        item["surface"]
        for item in carried
        if item.get("entity_type") == "Place" and item.get("surface")
    ]
    title_bindings: dict[str, list[str]] = {}
    for item in carried:
        hint = (item.get("title_hint") or "").lower()
        surf = item.get("surface")
        if hint and surf:
            for part in re.split(r"[/,;]", hint):
                key = part.strip()
                if key:
                    title_bindings.setdefault(key, [])
                    if surf not in title_bindings[key]:
                        title_bindings[key].append(surf)

    salient_names: list[str] = list(carried_persons)
    names_age = 1 if carried_persons else salience_window
    salient_places: list[str] = list(carried_places)
    places_age = 1 if carried_places else salience_window
    salient_times: list[str] = [time_meta["raw"]] if time_meta.get("raw") else []
    times_age = 1 if salient_times else salience_window

    person_resolve = _surfaces("person_pronoun", "resolve_unique")
    person_flag = _surfaces("person_pronoun", "always_flag")
    titles = _surfaces("title")
    title_lower_set = {item.lower() for item in titles}
    places = _surfaces("place_deixis")
    times = _surfaces("time_deixis")
    person_all = person_resolve + person_flag + titles

    for sent_idx, (sentence_start, sentence) in enumerate(_sentences(text)):
        names_here = _names(sentence)
        places_here = _places(sentence)
        times_here = _times(sentence)
        consumed: list[tuple[int, int]] = []

        # Cập nhật ánh xạ tước hiệu -> tên riêng xuất hiện ngay trong câu hiện tại
        for _, t_end, t_surface in _find_spans(sentence, titles):
            m_next = _FOLLOWING_PROPER_NAME.match(sentence[t_end:])
            if m_next:
                target = m_next.group(1).strip()
                if target not in _SKIP_NAMES:
                    key = t_surface.lower()
                    title_bindings.setdefault(key, [])
                    if target not in title_bindings[key]:
                        title_bindings[key].append(target)

        def add(
            local_start: int,
            local_end: int,
            kind: str,
            surface: str,
            pool: list[str],
            rule_if_resolved: str,
        ) -> None:
            antecedent, status = _one(pool)
            note = ""
            if status == "FLAGGED" and not pool:
                note = "không có tiền đề trong cửa sổ ngữ cảnh"
            elif status == "FLAGGED":
                note = "còn hơn một tiền đề ứng viên"
            hits.append({
                "surface": surface,
                "kind": kind,
                "start": sentence_start + local_start,
                "end": sentence_start + local_end,
                "antecedent": antecedent,
                "status": status,
                "note": note,
                "resolution_rule": rule_if_resolved if status == "resolved" else "",
            })
            consumed.append((local_start, local_end))

        # 1. Đại từ người resolve_unique
        for start, end, surface in _find_spans(sentence, person_resolve):
            before = sentence[:start]
            same_sent_names = _names(before)
            if same_sent_names:
                pool = same_sent_names
                rule = "intra_sentence_unique"
            else:
                pool = salient_names
                rule = "cross_chunk_salient_unique" if (sent_idx == 0 and carried_persons) else "salience_window_unique"
            add(start, end, "person", surface, pool, rule)

        # 2. Tước hiệu và xưng hô đặc biệt (có TITLE_ATTACHED_GUARD + tra niên hiệu/carried_title)
        for start, end, surface in _find_spans(sentence, person_flag + titles):
            if any(not (end <= old[0] or start >= old[1]) for old in consumed):
                continue
            word_class = "title" if surface.lower() in title_lower_set else "person_pronoun"

            if word_class == "title":
                # TITLE_ATTACHED_GUARD: bỏ qua khi tước hiệu gắn liền tên riêng đứng ngay sau (vd: "Vua Trần Nhân Tông")
                after = sentence[end:]
                before = sentence[:start]
                if _FOLLOWING_PROPER_NAME.match(after):
                    consumed.append((start, end))
                    continue
                # Hoặc tước hiệu là hậu tố của cụm tôn hiệu có tên riêng ngay trước (vd: "Hưng Đạo Đại Vương", "Nhân Tông Hoàng Đế")
                m_prev = _PRECEDING_PROPER_MOD.search(before)
                if m_prev and surface[0].isupper() and m_prev.group(1).strip() not in _SKIP_NAMES:
                    consumed.append((start, end))
                    continue

                # Thử giải tước hiệu độc lập bằng 2 quy tắc an toàn cao:
                # (a) Khớp duy nhất ánh xạ tước hiệu đã thấy (vd: "Đại vương" -> "Trần Quốc Tuấn")
                bound_targets = title_bindings.get(surface.lower(), [])
                if len(bound_targets) == 1:
                    hits.append({
                        "surface": surface,
                        "kind": "title",
                        "start": sentence_start + start,
                        "end": sentence_start + end,
                        "antecedent": bound_targets[0],
                        "status": "resolved",
                        "note": "",
                        "resolution_rule": "carried_title_match",
                    })
                    consumed.append((start, end))
                    continue

                # (b) Tước hiệu Vua/Hoàng đế khớp vua đương triều từ ref_historical_eras theo niên đại đoạn
                if surface.lower() in _MONARCH_TITLES and reigning_monarch:
                    hits.append({
                        "surface": surface,
                        "kind": "title",
                        "start": sentence_start + start,
                        "end": sentence_start + end,
                        "antecedent": reigning_monarch,
                        "status": "resolved",
                        "note": "",
                        "resolution_rule": "era_monarch_lookup",
                    })
                    consumed.append((start, end))
                    continue

            note = _policy_note(surface, word_class) or (
                "chức vị dùng chung, chưa lọc được một người theo mốc của đoạn"
                if word_class == "title"
                else "không nối tự động sang tiền đề"
            )
            hits.append({
                "surface": surface,
                "kind": _KIND_BY_CLASS[word_class],
                "start": sentence_start + start,
                "end": sentence_start + end,
                "antecedent": None,
                "status": "FLAGGED",
                "note": note,
                "resolution_rule": "",
            })
            consumed.append((start, end))

        # 3. Từ chỉ nơi
        for start, end, surface in _find_spans(sentence, places):
            before = sentence[:start]
            same_sent_places = _places(before)
            pool = same_sent_places or salient_places
            rule = "intra_sentence_place" if same_sent_places else "salience_window_place"
            add(start, end, "place", surface, pool, rule)

        # 4. Từ chỉ lúc
        for start, end, surface in _find_spans(sentence, times):
            before = sentence[:start]
            same_sent_times = _times(before)
            pool = same_sent_times or salient_times
            rule = "intra_sentence_time" if same_sent_times else "salience_window_time"
            add(start, end, "time", surface, pool, rule)

        # 5. Chủ ngữ ngầm (Zero Anaphora)
        if (
            not names_here
            and not _find_spans(sentence, person_all)
            and _IMPLICIT.match(sentence)
        ):
            antecedent, status = _one(salient_names)
            hits.append({
                "surface": sentence.split()[0],
                "kind": "implicit_subject",
                "start": sentence_start,
                "end": sentence_start + len(sentence.split()[0]),
                "antecedent": antecedent,
                "status": status,
                "note": "" if status == "resolved" else "câu khuyết chủ ngữ không có một tiền đề",
                "resolution_rule": "implicit_subject_salience" if status == "resolved" else "",
            })

        # Cập nhật bộ đệm trượt (Decaying Salience Memory, giữ tối đa W = salience_window câu)
        if names_here:
            salient_names = list(names_here)
            names_age = 0
        else:
            names_age += 1
            if names_age >= salience_window:
                salient_names = []

        if places_here:
            salient_places = list(places_here)
            places_age = 0
        else:
            places_age += 1
            if places_age >= salience_window:
                salient_places = []

        if times_here:
            salient_times = list(times_here)
            times_age = 0
        else:
            times_age += 1
            if times_age >= salience_window:
                salient_times = []

    return hits


def resolve_document_pronouns(
    chunks: list[dict],
    salience_window: int = SALIENCE_WINDOW,
    *,
    include_children: bool = False,
) -> list[dict]:
    """Chạy giải đại từ xuyên đoạn, truyền `carried_salient_entities` vào `context_envelope` của từng đoạn."""
    prev_salient: list[dict[str, Any]] = []
    prev_top_section = ""

    for chunk in chunks:
        role = chunk.get("role", "extract")
        if role == "definition" or (role == "child" and not include_children):
            chunk["pronouns"] = []
            chunk["standoff_mentions"] = []
            continue

        env = chunk.setdefault("context_envelope", {
            "section_path": [],
            "time_context": {"raw": chunk.get("time_context", "")},
            "prev_tail_sentences": [],
            "carried_salient_entities": [],
        })
        sec_path = env.get("section_path") or []
        top_section = sec_path[0] if sec_path else ""

        # Chỉ truyền thực thể nổi bật từ đoạn trước khi còn trong cùng phần/chương lớn
        carried: list[dict[str, Any]] = []
        if prev_salient and (top_section == prev_top_section or not top_section):
            carried.extend(prev_salient[:CARRIED_SALIENT_LIMIT])

        time_ctx = env.get("time_context") or {}
        monarch = (time_ctx.get("reigning_monarch") or "").strip()
        if monarch and not any(item.get("surface") == monarch for item in carried):
            carried.append({
                "surface": monarch,
                "entity_type": "Person",
                "title_hint": "vua / hoàng đế / hoàng thượng",
                "source": "ref_historical_eras",
            })

        env["carried_salient_entities"] = carried
        hits = resolve_pronouns(
            chunk["text"],
            context_envelope=env,
            salience_window=salience_window,
        )
        chunk["pronouns"] = hits
        chunk["standoff_mentions"] = hits

        # Rút tối đa CARRIED_SALIENT_LIMIT thực thể nổi bật cuối đoạn hiện tại cho đoạn kế tiếp
        bindings = extract_title_bindings(chunk["text"])
        reverse_title: dict[str, list[str]] = {}
        for title_key, targets in bindings.items():
            for tgt in targets:
                reverse_title.setdefault(tgt, [])
                if title_key not in reverse_title[tgt]:
                    reverse_title[tgt].append(title_key)

        tail_names: list[str] = []
        for _, sent in reversed(_sentences(chunk["text"])):
            for n in reversed(_names(sent)):
                if n not in tail_names:
                    tail_names.append(n)
                if len(tail_names) >= CARRIED_SALIENT_LIMIT:
                    break
            if len(tail_names) >= CARRIED_SALIENT_LIMIT:
                break
        tail_names.reverse()

        next_salient: list[dict[str, Any]] = []
        for name in tail_names:
            hints = reverse_title.get(name, [])
            next_salient.append({
                "surface": name,
                "entity_type": "Person",
                "title_hint": " / ".join(hints),
                "from_chunk": chunk.get("chunk_id", ""),
            })
        if next_salient:
            prev_salient = next_salient
        prev_top_section = top_section

    return chunks
