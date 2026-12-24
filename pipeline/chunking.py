# -*- coding: utf-8 -*-
"""Tách đoạn theo sự kiện 5W1H theo kiến trúc 3 lớp Standoff Context Envelope.

Nguyên tắc thiết kế (chuẩn ISO 24612 Standoff Annotation + Contextual Chunking):
- `text` (`core_text`) là nguyên văn bất biến, cắt tròn câu, KHÔNG nối overlap vào chuỗi gốc
  để bảo toàn tuyệt đối vị trí ký tự `start`/`end` cho cả 3 luồng gắn nhãn (Tay, PhoBERT, LLM).
- Mọi ngữ cảnh kế thừa (cây đề mục `section_path`, mốc niên hiệu/triều vua `time_context`,
  1–2 câu tròn cuối đoạn trước `prev_tail_sentences`, và thực thể nổi bật `carried_salient_entities`)
  được lưu tách biệt trong `context_envelope`.
- Độ dài mục tiêu `140–180` từ (mặc định `TARGET_WORDS = 160`, tối đa `MAX_WORDS = 200`) khớp
  trọn 1 cửa sổ `256` BPE tokens của `vinai/phobert-base-v2` kèm thẻ ngữ cảnh `[CTX]`.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

KIND_LABEL = {
    "person": "đại từ người",
    "title": "tước hiệu",
    "place": "từ chỉ nơi",
    "time": "từ chỉ lúc",
    "implicit_subject": "chủ ngữ ngầm",
}

RELATION_LABEL = {"LOCATED_IN": "thuộc"}

MIN_WORDS = 80
TARGET_WORDS = 160
MAX_WORDS = 200
CHILD_WORDS = 160
PREV_TAIL_SENTENCES = 2
PREV_TAIL_MAX_WORDS = 60
CARRIED_SALIENT_LIMIT = 2

ROOT = Path(__file__).resolve().parents[1]
REFERENCE_PATH = ROOT / "data" / "init_reference.json"

_HEADING = re.compile(r"^(#{1,3})\s+\S")
_TEMPORAL = re.compile(
    r"^(?:năm|tháng|ngày|mùa\s+(?:xuân|hạ|thu|đông)|niên hiệu|đời vua|thời nhà|"
    r"bấy giờ|đến thời|sau đó|năm sau)\b",
    re.IGNORECASE,
)
_SPATIAL = re.compile(r"^(?:tại|ở|về phía)\b", re.IGNORECASE)
_SOLAR_YEAR = re.compile(r"\b(1\d{3}|9\d{2}|[1-8]\d{2})\b")
_SENTENCE_END = ".!?…"


@lru_cache(maxsize=1)
def _load_reference_eras() -> tuple[dict[str, Any], ...]:
    if not REFERENCE_PATH.is_file():
        return ()
    try:
        payload = json.loads(REFERENCE_PATH.read_text(encoding="utf-8"))
        return tuple(payload.get("eras", ()))
    except Exception:
        return ()


def resolve_time_metadata(raw_time: str, section_path: list[str] | None = None, text: str = "") -> dict[str, Any]:
    """Suy ra niên hiệu, năm dương lịch và vua đương triều (nếu khớp duy nhất) từ ref_historical_eras."""
    combined = " ".join(
        part for part in [raw_time, *(section_path or ()), text[:240]] if part
    )
    eras = _load_reference_eras()

    # 1. Ưu tiên khớp đích danh tên niên hiệu trong ref_historical_eras
    matched_era = None
    lower_combined = combined.lower()
    for era in eras:
        era_name = (era.get("era_name") or "").strip()
        if era_name and re.search(r"(?<![\w])" + re.escape(era_name.lower()) + r"(?![\w])", lower_combined):
            matched_era = era
            break

    # 2. Tìm năm dương lịch (tránh nhầm năm tr.c.ng.)
    solar_year: int | None = None
    if "tr.c.ng" not in lower_combined and "tcn" not in lower_combined:
        m = _SOLAR_YEAR.search(raw_time or " ".join(section_path or ()))
        if not m:
            m = _SOLAR_YEAR.search(text[:240])
        if m:
            solar_year = int(m.group(1))

    # 3. Nếu chưa khớp tên niên hiệu nhưng có năm dương lịch, kiểm tra xem năm rơi vào đúng 1 niên hiệu không
    if matched_era is None and solar_year is not None:
        candidates = [
            era for era in eras
            if era.get("start_year_solar") is not None
            and era.get("end_year_solar") is not None
            and int(era["start_year_solar"]) <= solar_year <= int(era["end_year_solar"])
        ]
        if len(candidates) == 1:
            matched_era = candidates[0]

    return {
        "raw": raw_time,
        "solar_year": solar_year,
        "era_id": matched_era.get("era_id") if matched_era else None,
        "era_name": matched_era.get("era_name") if matched_era else None,
        "dynasty_name": matched_era.get("dynasty_name") if matched_era else None,
        "reigning_monarch": matched_era.get("king_name") if matched_era else None,
    }


def word_count(text: str) -> int:
    return len(text.split())


def _push(found: list[tuple[int, str]], text: str, start: int, end: int) -> None:
    piece = text[start:end]
    stripped = piece.strip()
    if stripped:
        found.append((start + len(piece) - len(piece.lstrip()), stripped))


def sentence_spans(text: str) -> list[tuple[int, str]]:
    """Câu kèm vị trí bắt đầu. Không cắt trong ngoặc; xuống dòng luôn cắt."""
    found: list[tuple[int, str]] = []
    depth = 0
    start = 0
    index = 0
    size = len(text)
    while index < size:
        char = text[index]
        if char == "\n":
            _push(found, text, start, index)
            depth = 0
            start = index + 1
        elif char == "(":
            depth += 1
        elif char == ")" and depth:
            depth -= 1
        elif char.isspace() and depth == 0 and index and text[index - 1] in _SENTENCE_END:
            _push(found, text, start, index)
            start = index + 1
        index += 1
    _push(found, text, start, size)
    return found


def _sentences(text: str) -> list[str]:
    return [sentence for _, sentence in sentence_spans(text)]


def _blocks(text: str) -> list[str]:
    return [block.strip() for block in re.split(r"\n\s*\n", text.strip()) if block.strip()]


def heading_level(line: str) -> int:
    match = _HEADING.match(line.strip())
    return len(match.group(1)) if match else 0


def _clean_heading_text(line: str) -> str:
    return line.lstrip("#").strip()


def _tail_sentences(text: str, max_sentences: int = PREV_TAIL_SENTENCES, max_words: int = PREV_TAIL_MAX_WORDS) -> list[str]:
    """Lấy 1–2 câu tròn cuối của đoạn trước (không bao giờ cắt ngang giữa câu) làm ngữ cảnh đọc."""
    non_heading = [s for s in _sentences(text) if not heading_level(s)]
    if not non_heading:
        return []
    picked: list[str] = []
    total_w = 0
    for sent in reversed(non_heading):
        w = word_count(sent)
        if picked and (len(picked) >= max_sentences or total_w + w > max_words):
            break
        picked.append(sent)
        total_w += w
        if len(picked) >= max_sentences:
            break
    picked.reverse()
    return picked


def _render(items: list[tuple[str, str]]) -> str:
    out = ""
    for separator, text in items:
        out = text if not out else out + separator + text
    return out.strip()


def _flush(
    chunks: list[dict],
    items: list[tuple[str, str]],
    prev_tail: list[str],
    group: str,
    time_context: str,
    section_path: list[str],
) -> None:
    body = _render(items)
    if not body:
        return
    chunks.append({
        "text": body,
        "overlap_prefix": " ".join(prev_tail),
        "prev_tail_sentences": list(prev_tail),
        "context_prefix": "",
        "group": group,
        "time_context": time_context,
        "section_path": list(section_path),
    })


def _split_block(
    block: str,
    min_words: int,
    group: str = "",
    time_context: str = "",
    section_path: list[str] | None = None,
) -> list[dict]:
    lines = [line.strip() for line in block.splitlines() if line.strip()]
    headings: list[str] = []
    while lines and heading_level(lines[0]):
        headings.append(lines.pop(0))
    items: list[tuple[str, str]] = [("\n", heading) for heading in headings]
    chunks: list[dict] = []
    prev_tail: list[str] = []
    sec_path = list(section_path or ())
    for line in lines:
        for position, sentence in enumerate(_sentences(line)):
            separator = "\n" if position == 0 else " "
            current_text = _render(items)
            can_cut = word_count(current_text) >= min_words
            starts_new = bool(_TEMPORAL.match(sentence) or _SPATIAL.match(sentence))
            if can_cut and starts_new and items:
                _flush(chunks, items, prev_tail, group, time_context, sec_path)
                prev_tail = _tail_sentences(current_text)
                time_context = group
                items = []
                separator = "\n"
            items.append((separator, sentence))
    if items:
        _flush(chunks, items, prev_tail, group, time_context, sec_path)
    return chunks


def _starts_heading(text: str) -> bool:
    first = text.strip().splitlines()[0] if text.strip() else ""
    return bool(heading_level(first))


def _merge_short(chunks: list[dict], min_words: int, target_words: int = TARGET_WORDS) -> list[dict]:
    if not chunks:
        return []
    merged: list[dict] = []
    index = 0
    while index < len(chunks):
        current = chunks[index]
        size = word_count(current["text"])
        short = size < min_words
        has_next = index + 1 < len(chunks)
        nxt = chunks[index + 1] if has_next else None
        next_is_new_event = has_next and _starts_heading(nxt["text"])
        previous = merged[-1] if merged else None
        fits_previous = (
            previous is not None
            and previous["group"] == current["group"]
            and word_count(previous["text"]) + size <= target_words
        )
        fits_next = (
            nxt is not None
            and nxt["group"] == current["group"]
            and word_count(nxt["text"]) + size <= target_words
        )
        if short and next_is_new_event and fits_previous:
            previous["text"] = (previous["text"].rstrip() + "\n\n" + current["text"].strip()).strip()
            index += 1
            continue
        if short and fits_next:
            prefix = current["text"].strip()
            nxt["context_prefix"] = prefix if not nxt["context_prefix"] else (
                current["context_prefix"] + "\n\n" + prefix
            ).strip()
            nxt["text"] = (prefix + "\n\n" + nxt["text"]).strip()
            if current["overlap_prefix"] and not nxt["overlap_prefix"]:
                nxt["overlap_prefix"] = current["overlap_prefix"]
                nxt["prev_tail_sentences"] = list(current["prev_tail_sentences"])
            nxt["time_context"] = current["time_context"]
            if current.get("section_path") and not nxt.get("section_path"):
                nxt["section_path"] = list(current["section_path"])
            index += 1
            continue
        merged.append(current)
        index += 1
    return merged


def _children(parent_text: str, child_words: int = CHILD_WORDS) -> list[str]:
    sentences = _sentences(parent_text)
    children: list[str] = []
    current: list[str] = []
    for sentence in sentences:
        trial = " ".join(current + [sentence])
        if current and word_count(trial) > child_words:
            children.append(" ".join(current))
            current = [sentence]
        else:
            current.append(sentence)
    if current:
        tail = " ".join(current)
        if children and word_count(tail) < child_words // 5:
            children[-1] += " " + tail
        else:
            children.append(tail)
    return children


def _pieces(text: str, min_words: int) -> list[dict]:
    """Khối có tiêu đề phân cấp (H1/H2/H3): duy trì cây đề mục `section_path` và mốc năm."""
    pieces: list[dict] = []
    group = ""
    pending: list[str] = []
    heading_stack: dict[int, str] = {}

    def current_section_path() -> list[str]:
        return [heading_stack[lvl] for lvl in sorted(heading_stack) if heading_stack[lvl]]

    def update_heading_stack(line: str, level: int) -> None:
        heading_stack[level] = _clean_heading_text(line)
        for deeper in list(heading_stack):
            if deeper > level:
                del heading_stack[deeper]

    for block in _blocks(text):
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        levels = [heading_level(line) for line in lines]
        if all(levels):
            for line, level in zip(lines, levels):
                if level == 2:
                    if any(heading_level(item) == 2 for item in pending):
                        pieces.extend(
                            _split_block("\n".join(pending), min_words, group, "", current_section_path())
                        )
                        pending = []
                    group = _clean_heading_text(line)
                update_heading_stack(line, level)
                pending.append(line)
            continue

        # Cập nhật heading_stack nếu block hỗn hợp mở đầu bằng dòng heading
        for line, level in zip(lines, levels):
            if level == 0:
                break
            if level == 2:
                group = _clean_heading_text(line)
            update_heading_stack(line, level)

        if pending:
            block = "\n".join(pending + [block])
            opens_with_year = any(heading_level(line) == 2 for line in pending)
            pending = []
        else:
            opens_with_year = False
        time_context = "" if opens_with_year else group
        pieces.extend(_split_block(block, min_words, group, time_context, current_section_path()))

    if pending:
        pieces.extend(_split_block("\n".join(pending), min_words, group, "", current_section_path()))
    return pieces


def split_document(
    text: str,
    source_title: str,
    min_words: int = MIN_WORDS,
    max_words: int = MAX_WORDS,
    target_words: int = TARGET_WORDS,
) -> list[dict]:
    """Tách văn bản thành các đoạn có `text` bất biến và `context_envelope` tách biệt."""
    title = source_title.strip()
    if not text.strip():
        return []
    pieces = _merge_short(_pieces(text, min_words), min_words, max(target_words, min_words))
    records: list[dict] = []
    number = 1
    prev_extract_text = ""
    prev_group = ""
    for piece in pieces:
        # Không nối overlap_prefix vào core_text (tránh lặp văn bản và hỏng offset start/end)
        body = piece["text"].strip()
        prev_tail = list(piece.get("prev_tail_sentences") or ())
        if not prev_tail and prev_extract_text and piece["group"] == prev_group:
            prev_tail = _tail_sentences(prev_extract_text)
        overlap_prefix = piece["overlap_prefix"].strip() or " ".join(prev_tail)

        sec_path = list(piece.get("section_path") or ())
        time_meta = resolve_time_metadata(piece["time_context"] or piece["group"], sec_path, body)
        envelope = {
            "section_path": sec_path,
            "time_context": time_meta,
            "prev_tail_sentences": prev_tail,
            "carried_salient_entities": [],
        }

        parent_id = "chunk_%04d" % number
        record = {
            "chunk_id": parent_id,
            "chunk_index": number,
            "source_title": title,
            "text": body,
            "word_count": word_count(body),
            "context_prefix": piece["context_prefix"],
            "overlap_prefix": overlap_prefix,
            "time_context": piece["time_context"],
            "context_envelope": envelope,
            "parent_chunk_id": None,
            "role": "extract",
        }
        records.append(record)
        prev_extract_text = body
        prev_group = piece["group"]
        number += 1

        if word_count(body) > max_words:
            record["role"] = "parent"
            child_prev_tail = prev_tail
            for child_text in _children(body, child_words=min(CHILD_WORDS, max_words)):
                child_env = {
                    "section_path": sec_path,
                    "time_context": time_meta,
                    "prev_tail_sentences": list(child_prev_tail),
                    "carried_salient_entities": [],
                }
                records.append({
                    "chunk_id": "chunk_%04d" % number,
                    "chunk_index": number,
                    "source_title": title,
                    "text": child_text,
                    "word_count": word_count(child_text),
                    "context_prefix": "",
                    "overlap_prefix": " ".join(child_prev_tail),
                    "time_context": piece["time_context"],
                    "context_envelope": child_env,
                    "parent_chunk_id": parent_id,
                    "role": "child",
                })
                child_prev_tail = _tail_sentences(child_text)
                number += 1
    return records


def build_phobert_context_header(chunk: dict) -> str:
    """Tạo thẻ ngữ cảnh gọn `[CTX] ... [/CTX]` để đưa vào đầu cửa sổ PhoBERT Fast Path (mask label = -100)."""
    env = chunk.get("context_envelope") or {}
    parts: list[str] = []
    time_ctx = env.get("time_context") or {}
    if time_ctx.get("solar_year"):
        parts.append(str(time_ctx["solar_year"]))
    elif chunk.get("time_context"):
        parts.append(str(chunk["time_context"])[:40])
    if time_ctx.get("dynasty_name"):
        parts.append(f"Nhà {time_ctx['dynasty_name']}")
    sec_path = env.get("section_path") or []
    if sec_path:
        parts.append(sec_path[-1][:45])
    carried = env.get("carried_salient_entities") or []
    for item in carried[:CARRIED_SALIENT_LIMIT]:
        surf = item.get("surface")
        if surf and surf not in parts:
            parts.append(surf)
    if time_ctx.get("reigning_monarch") and time_ctx["reigning_monarch"] not in parts:
        parts.append(f"Vua: {time_ctx['reigning_monarch']}")
    if not parts:
        return ""
    return "[CTX] " + " | ".join(parts) + " [/CTX]"


def build_llm_prompt_blocks(chunk: dict) -> dict[str, Any]:
    """Tách rõ khối READ_ONLY_CONTEXT và TARGET_TEXT cho nhánh AI Verify Path (LLM Arbiter)."""
    env = chunk.get("context_envelope") or {}
    mentions = chunk.get("standoff_mentions") or chunk.get("pronouns") or []
    flagged = [m for m in mentions if m.get("status") == "FLAGGED"]
    resolved = [m for m in mentions if m.get("status") == "resolved"]
    return {
        "read_only_context": {
            "source_title": chunk.get("source_title", ""),
            "section_path": env.get("section_path", []),
            "time_context": env.get("time_context", {}),
            "prev_tail_sentences": env.get("prev_tail_sentences", []),
            "carried_salient_entities": env.get("carried_salient_entities", []),
            "resolved_mentions": resolved,
            "flagged_mentions_to_disambiguate": flagged,
        },
        "target_text": chunk.get("text", ""),
    }


def render_chunk_text(
    chunk: dict,
    hits: list[dict] | None = None,
    *,
    show_role: bool = True,
    unresolved_label: str = "FLAGGED",
) -> str:
    """Định dạng văn bản một đoạn (sử liệu hoặc định nghĩa từ chú thích) để ghi ra chunk-NNNN.txt."""
    lines = [
        "Văn bản: %s" % chunk["source_title"],
        "Thứ tự: %d" % chunk["chunk_index"],
        "Mã đoạn: %s" % chunk["chunk_id"],
    ]
    if show_role:
        lines.append("Loại đoạn: %s" % ("định nghĩa từ chú thích" if chunk.get("role") == "definition" else "sử liệu"))
    lines.append("Số từ: %d" % chunk["word_count"])
    if chunk.get("time_context"):
        lines.append("Mốc năm: %s" % chunk["time_context"])
    env = chunk.get("context_envelope") or {}
    sec_path = env.get("section_path") or []
    if sec_path:
        lines.append("Cây đề mục: %s" % " > ".join(sec_path))
    prev_tail = env.get("prev_tail_sentences") or []
    if prev_tail:
        lines.append("Ngữ cảnh đoạn trước (chỉ đọc): %s" % " ".join(prev_tail))
    if chunk.get("role") == "definition":
        lines.append("Chú thích: trang %d, số %d, gắn với %s" % (
            chunk["page"], chunk["note_number"], chunk.get("anchor_chunk_id") or "(không tìm thấy đoạn)"))
    lines += ["", chunk["text"], ""]
    if chunk.get("role") == "definition":
        lines.append("Quan hệ đề xuất:")
        relations = chunk.get("relations") or []
        if not relations:
            lines.append("- Không có.")
        for relation in relations:
            line = '- %s %s %s [%s] "%s"' % (
                relation["head"],
                RELATION_LABEL.get(relation["relation_type"], relation["relation_type"]),
                relation["tail"],
                relation["verification_status"],
                relation["quote"],
            )
            if relation.get("note"):
                line += ". " + relation["note"]
            lines.append(line)
    else:
        lines.append("Giải đại từ:")
        pronouns = chunk.get("pronouns", []) if hits is None else hits
        if not pronouns:
            lines.append("- Không có span đại từ, tước hiệu hay từ chỉ trỏ.")
        for hit in pronouns:
            label = KIND_LABEL[hit["kind"]]
            if hit["status"] == "resolved":
                lines.append('- "%s" (%s) → %s' % (hit["surface"], label, hit["antecedent"]))
            else:
                lines.append('- "%s" (%s) → %s. %s' % (hit["surface"], label, unresolved_label, hit["note"]))
    lines.append("")
    return "\n".join(lines)


def write_chunk_files(
    out_dir: Path,
    chunks: list[dict],
    *,
    show_role: bool = True,
    unresolved_label: str = "FLAGGED",
) -> int:
    """Xóa các file đoạn cũ và ghi chunk-NNNN.txt cho mọi đoạn không phải đoạn con."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in list(out_dir.glob("doan-*.txt")) + list(out_dir.glob("chunk-*.txt")):
        old.unlink()
    written = 0
    for chunk in chunks:
        if chunk.get("role") == "child":
            continue
        path = out_dir / ("chunk-%04d.txt" % chunk["chunk_index"])
        path.write_text(
            render_chunk_text(chunk, show_role=show_role, unresolved_label=unresolved_label),
            encoding="utf-8",
        )
        written += 1
    return written
