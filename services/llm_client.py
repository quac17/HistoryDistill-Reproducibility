# -*- coding: utf-8 -*-
"""Client LLM OpenAI-compatible + chế độ mock cho unittest."""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

PROMPTS_DIR = Path(__file__).resolve().parents[1] / "prompts"
PROMPT_FILE = PROMPTS_DIR / "extract_5w1h.txt"


class LlmNotConfigured(Exception):
    def __init__(self, message: str = "Chưa cấu hình LLM extract.") -> None:
        self.message = message


class LlmError(Exception):
    def __init__(self, message: str) -> None:
        self.message = message


@dataclass(frozen=True)
class LlmConfig:
    mode: str  # mock | live
    base_url: str
    api_key: str
    model: str
    timeout_s: float = 60.0

    @classmethod
    def from_env(cls) -> "LlmConfig":
        mode = (os.environ.get("EXTRACT_LLM_MODE") or "mock").strip().lower()
        if mode not in {"mock", "live"}:
            mode = "mock"
        return cls(
            mode=mode,
            base_url=(os.environ.get("EXTRACT_LLM_BASE_URL") or "").rstrip("/"),
            api_key=os.environ.get("EXTRACT_LLM_API_KEY") or "",
            model=os.environ.get("EXTRACT_LLM_MODEL") or "gpt-4o-mini",
            timeout_s=float(os.environ.get("EXTRACT_LLM_TIMEOUT_S") or "60"),
        )


def load_extract_prompt(text: str) -> str:
    template = PROMPT_FILE.read_text(encoding="utf-8")
    return template.replace("<<<TEXT>>>", text)


def _person_entity(text: str, local_id: str, name: str) -> dict[str, Any]:
    start = text.index(name)
    end = start + len(name)
    return {
        "local_id": local_id,
        "entity_type": "Person",
        "canonical_name": {"value": name, "quote": name, "start": start, "end": end},
    }


def _event_entity(text: str, local_id: str, name: str) -> dict[str, Any]:
    start = text.index(name)
    end = start + len(name)
    return {
        "local_id": local_id,
        "entity_type": "Event",
        "canonical_name": {"value": name, "quote": name, "start": start, "end": end},
        "event_type": {"value": "MilitaryBattle", "quote": name, "start": start, "end": end},
    }


def _mock_payload_for_text(text: str) -> dict[str, Any]:
    """JSON hợp lệ tối thiểu cho unittest / demo offline."""
    if "Trần Quốc Tuấn" in text and "trận Bạch Đằng" in text:
        phrase = "Trần Quốc Tuấn chỉ huy trận Bạch Đằng"
        relations: list[dict[str, Any]] = []
        if phrase in text:
            relations = [{
                "head_local_id": "p1",
                "relation_type": "COMMANDED",
                "tail_local_id": "e1",
                "quote": phrase,
                "start": text.index(phrase),
                "end": text.index(phrase) + len(phrase),
            }]
        return {
            "entities": [
                _person_entity(text, "p1", "Trần Quốc Tuấn"),
                _event_entity(text, "e1", "trận Bạch Đằng"),
            ],
            "relations": relations,
        }

    for candidate in (
        "Trần Quốc Tuấn",
        "Lê Lợi",
        "Nguyễn Trãi",
        "Ngô Quyền",
        "Nguyễn Huệ",
        "Lý Thường Kiệt",
        "Đinh Bộ Lĩnh",
        "Hai Bà Trưng",
        "Trần Nhân Tông",
        "Trần Hưng Đạo",
        "Hưng Đạo Vương",
        "Lý Công Uẩn",
        "Thái Tổ",
        "Hoằng Tháo",
        "Nguyễn Khoái",
    ):
        if candidate in text:
            return {
                "entities": [_person_entity(text, "p1", candidate)],
                "relations": [],
            }

    token = re.split(r"\s+", text.strip())[0].strip(".,;:")
    if not token or token not in text:
        raise LlmError("Mock không tạo được nhãn cho đoạn rỗng hoặc bất thường")
    return {
        "entities": [_person_entity(text, "p1", token)],
        "relations": [],
    }


def _extract_json_object(content: str) -> dict[str, Any]:
    content = content.strip()
    if content.startswith("```"):
        content = re.sub(r"^```(?:json)?\s*", "", content)
        content = re.sub(r"\s*```$", "", content)
    try:
        data = json.loads(content)
    except json.JSONDecodeError as exc:
        match = re.search(r"\{.*\}", content, flags=re.DOTALL)
        if not match:
            raise LlmError("LLM không trả JSON hợp lệ: %s" % exc) from exc
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError as exc2:
            raise LlmError("LLM không trả JSON hợp lệ: %s" % exc2) from exc2
    if not isinstance(data, dict):
        raise LlmError("JSON gốc phải là object")
    return data


def complete_extract_json(text: str, config: LlmConfig | None = None) -> dict[str, Any]:
    cfg = config or LlmConfig.from_env()
    if cfg.mode == "mock":
        return _mock_payload_for_text(text)
    if not cfg.base_url or not cfg.api_key:
        raise LlmNotConfigured(
            "Thiếu EXTRACT_LLM_BASE_URL hoặc EXTRACT_LLM_API_KEY (hoặc đặt EXTRACT_LLM_MODE=mock)."
        )
    prompt = load_extract_prompt(text)
    url = cfg.base_url + "/chat/completions"
    headers = {
        "Authorization": "Bearer " + cfg.api_key,
        "Content-Type": "application/json",
    }
    body = {
        "model": cfg.model,
        "temperature": 0,
        "messages": [
            {"role": "system", "content": "Chỉ trả JSON hợp lệ theo schema trích xuất."},
            {"role": "user", "content": prompt},
        ],
    }
    try:
        with httpx.Client(timeout=cfg.timeout_s) as client:
            response = client.post(url, headers=headers, json=body)
    except httpx.HTTPError as exc:
        raise LlmError("Lỗi gọi LLM: %s" % exc) from exc
    if response.status_code >= 400:
        raise LlmError("LLM HTTP %s: %s" % (response.status_code, response.text[:500]))
    try:
        payload = response.json()
        content = payload["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
        raise LlmError("Phản hồi LLM không đúng dạng Chat Completions") from exc
    return _extract_json_object(str(content))
