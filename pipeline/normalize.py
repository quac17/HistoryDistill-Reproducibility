# -*- coding: utf-8 -*-
"""Chuẩn hóa mốc thời gian, niên hiệu và đơn vị đo trên chuỗi gốc.

Giữ raw_text / raw_expression. Chỉ điền khoảng dương lịch hoặc SI khi danh mục
có hệ số hoặc khoảng năm rõ. Không cấp mã chủ thể.
"""
from __future__ import annotations

import json
import re
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
REFERENCE_PATH = ROOT / "data" / "init_reference.json"

_GANZHI_STEMS = ("Giáp", "Ất", "Bính", "Đinh", "Mậu", "Kỷ", "Canh", "Tân", "Nhâm", "Quý")
_GANZHI_BRANCHES = (
    "Tý", "Sửu", "Dần", "Mão", "Thìn", "Tỵ", "Ngọ", "Mùi", "Thân", "Dậu", "Tuất", "Hợi",
)
_BRANCH_ALIASES = {"Tuất": ("Tuất", "tuất"), "Tỵ": ("Tỵ", "Tỵ", "tỵ", "ty")}


@lru_cache(maxsize=1)
def load_catalogs() -> dict[str, Any]:
    payload = json.loads(REFERENCE_PATH.read_text(encoding="utf-8"))
    eras: dict[str, list[dict[str, Any]]] = {}
    for item in payload["eras"]:
        eras.setdefault(item["era_name"].lower(), []).append(item)
    units = {item["raw_unit_name"].lower(): item for item in payload["units"]}
    ganzhi = set()
    stems = payload.get("ganzhi_stems", list(_GANZHI_STEMS))
    branches = payload.get("ganzhi_branches", list(_GANZHI_BRANCHES))
    for index in range(60):
        ganzhi.add("%s %s" % (stems[index % 10], branches[index % 12]))
    return {"eras": eras, "units": units, "ganzhi": ganzhi}


def _norm_space(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())


def _find_ganzhi(text: str) -> list[dict[str, Any]]:
    catalog = load_catalogs()["ganzhi"]
    hits = []
    pattern = re.compile(
        r"(Giáp|Ất|Bính|Đinh|Mậu|Kỷ|Canh|Tân|Nhâm|Quý)\s*"
        r"(Tý|Sửu|Dần|Mão|Thìn|Tỵ|Ty|Ngọ|Mùi|Thân|Dậu|Tuất|tuất|Hợi)",
        re.IGNORECASE,
    )
    for match in pattern.finditer(text):
        stem = match.group(1)
        branch_raw = match.group(2)
        branch = "Tỵ" if branch_raw.lower() in ("tỵ", "ty") else branch_raw[0].upper() + branch_raw[1:]
        if branch.lower() == "tuất":
            branch = "Tuất"
        name = "%s %s" % (stem[0].upper() + stem[1:], branch)
        # Chuẩn hóa dấu hoa của stem đã có sẵn Unicode.
        for candidate in catalog:
            if candidate.replace(" ", "").lower() == name.replace(" ", "").lower():
                name = candidate
                break
        start, end = match.span()
        compact = {item.replace(" ", "").lower(): item for item in catalog}
        resolved = compact.get(name.replace(" ", "").lower())
        hits.append({
            "kind": "ganzhi",
            "raw_text": text[start:end],
            "lunar_year_ganzhi": resolved or name,
            "start": start,
            "end": end,
            "status": "resolved" if resolved else "FLAGGED",
        })
    return hits


def _era_hit(text: str, era_name: str, era_year: int, start: int, end: int) -> dict[str, Any]:
    eras = load_catalogs()["eras"]
    era_name = _norm_space(era_name)
    key = era_name.lower()
    if key.startswith("hiệu "):
        era_name = era_name.split(" ", 1)[-1]
        key = era_name.lower()
    raw = text[start:end]
    candidates = eras.get(key) or []
    if not candidates:
        return {
            "kind": "era",
            "raw_text": raw,
            "era_name": era_name,
            "era_id": None,
            "era_year": era_year,
            "solar_year_start": None,
            "solar_year_end": None,
            "start": start,
            "end": end,
            "status": "FLAGGED",
            "note": "Niên hiệu chưa có trong danh mục",
        }
    matched: list[tuple[dict[str, Any], int]] = []
    for item in candidates:
        solar = item["start_year_solar"] + era_year - 1
        end_year = item.get("end_year_solar")
        if solar < item["start_year_solar"]:
            continue
        if end_year is not None and solar > end_year:
            continue
        matched.append((item, solar))
    if len(matched) == 1:
        item, solar = matched[0]
        return {
            "kind": "era",
            "raw_text": raw,
            "era_name": item["era_name"],
            "era_id": item["era_id"],
            "era_year": era_year,
            "solar_year_start": solar,
            "solar_year_end": solar,
            "start": start,
            "end": end,
            "status": "resolved",
            "note": "",
        }
    if len(matched) > 1:
        return {
            "kind": "era",
            "raw_text": raw,
            "era_name": era_name,
            "era_id": None,
            "era_year": era_year,
            "solar_year_start": None,
            "solar_year_end": None,
            "start": start,
            "end": end,
            "status": "FLAGGED",
            "note": "Nhiều niên hiệu trùng tên khớp năm thứ; chưa đủ chắc",
        }
    # Có tên trong danh mục nhưng năm thứ không nằm trong khoảng nào
    only = candidates[0] if len(candidates) == 1 else None
    return {
        "kind": "era",
        "raw_text": raw,
        "era_name": only["era_name"] if only else era_name,
        "era_id": only["era_id"] if only else None,
        "era_year": era_year,
        "solar_year_start": None,
        "solar_year_end": None,
        "start": start,
        "end": end,
        "status": "FLAGGED",
        "note": "Năm thứ vượt khoảng niên hiệu trong danh mục",
    }


def _find_eras(text: str) -> list[dict[str, Any]]:
    hits = []
    seen: set[tuple[int, int]] = set()
    # Tên niên hiệu tới bốn tiếng. Bắt buộc tiền tố niên hiệu/hiệu ở mẫu 1
    # để không nuốt chữ «niên hiệu» vào tên khi {0,3} quá rộng.
    name_group = r"([\w]+(?:\s+[\w]+){0,3})"
    patterns = (
        re.compile(
            r"(?:niên\s*hiệu|hiệu)\s*%s\s*(?:năm\s*)?thứ\s*(\d{1,2})" % name_group,
            re.IGNORECASE | re.UNICODE,
        ),
        re.compile(
            r"(?<![\w])(?!niên\b)(?!hiệu\b)%s\s*(?:năm\s*)?thứ\s*(\d{1,2})" % name_group,
            re.IGNORECASE | re.UNICODE,
        ),
        re.compile(
            r"năm\s*thứ\s*(\d{1,2})\s*(?:niên\s*)?hiệu\s*%s" % name_group,
            re.IGNORECASE | re.UNICODE,
        ),
    )
    for index, pattern in enumerate(patterns):
        for match in pattern.finditer(text):
            if index in (0, 1):
                era_name, era_year = match.group(1), int(match.group(2))
            else:
                era_year, era_name = int(match.group(1)), match.group(2)
            span = match.span()
            if span in seen:
                continue
            # Bỏ khớp con nằm trong khớp đã nhận (tránh trùng tiền tố / không tiền tố).
            if any(s <= span[0] and span[1] <= e for s, e in seen):
                continue
            seen.add(span)
            hits.append(_era_hit(text, era_name, era_year, span[0], span[1]))
    return hits


def _find_solar_years(text: str) -> list[dict[str, Any]]:
    hits = []
    for match in re.finditer(r"(?<!\d)((?:1[0-9]{3}|20[0-2]\d))(?!\d)", text):
        year = int(match.group(1))
        start, end = match.span(1)
        hits.append({
            "kind": "solar_year",
            "raw_text": match.group(1),
            "solar_year_start": year,
            "solar_year_end": year,
            "start": start,
            "end": end,
            "status": "resolved",
        })
    return hits


def normalize_time_spans(text: str) -> list[dict[str, Any]]:
    """Trích mốc thời gian từ đoạn chữ. Không cấp mã TIM."""
    text = text or ""
    spans = []
    spans.extend(_find_eras(text))
    spans.extend(_find_ganzhi(text))
    spans.extend(_find_solar_years(text))
    spans.sort(key=lambda item: (item["start"], item["end"]))
    return spans


def _troop_context(window: str) -> bool:
    return bool(re.search(r"quân|binh|lính|chiến|đội", window, re.IGNORECASE))


def normalize_measurements(text: str) -> list[dict[str, Any]]:
    """Tách số đo. Chỉ điền SI khi đơn vị có hệ số và ngữ cảnh khớp."""
    text = text or ""
    units = load_catalogs()["units"]
    unit_names = sorted(units.keys(), key=len, reverse=True)
    if not unit_names:
        return []
    unit_alt = "|".join(re.escape(name) for name in unit_names)
    pattern = re.compile(
        r"(\d+(?:[.,]\d+)?)\s*(%s)\b" % unit_alt,
        re.IGNORECASE,
    )
    hits = []
    for match in pattern.finditer(text):
        quantity = Decimal(match.group(1).replace(",", "."))
        unit_raw = match.group(2).lower()
        item = units[unit_raw]
        start, end = match.span()
        window = text[max(0, start - 12): min(len(text), end + 12)]
        raw_expression = text[start:end]
        factor = item.get("conversion_factor")
        si_unit = item.get("si_unit")
        status = "resolved"
        note = item.get("historical_context") or ""
        normalized = None
        out_si = None
        target_type = item.get("category")

        if unit_raw == "vạn":
            if _troop_context(window) and factor is not None:
                normalized = quantity * Decimal(str(factor))
                out_si = si_unit
                target_type = "TROOP_SIZE"
                note = "tham chiếu thập phân, 1 vạn = 10000"
            else:
                status = "FLAGGED"
                note = "Vạn chỉ đổi SI khi ngữ cảnh là quân số"
        elif factor is None or si_unit is None:
            status = "FLAGGED"
            note = item.get("historical_context") or "Chưa chọn được hệ số"
        else:
            normalized = quantity * Decimal(str(factor))
            out_si = si_unit

        hits.append({
            "raw_expression": raw_expression,
            "quantity_raw": quantity,
            "unit_raw": unit_raw,
            "target_type": target_type,
            "normalized_value_si": normalized,
            "si_unit": out_si,
            "conversion_note": note,
            "unit_id": item["unit_id"],
            "start": start,
            "end": end,
            "status": status,
        })
    return hits


def normalize_passage(text: str) -> dict[str, Any]:
    return {
        "text": text,
        "time_spans": normalize_time_spans(text),
        "measurements": normalize_measurements(text),
    }
