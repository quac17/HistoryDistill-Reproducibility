# -*- coding: utf-8 -*-
"""Client LLM Arbiter (Verify-Only) — hỗ trợ Vertex AI (ADC), Gemini API Key và backup DeepSeek."""
from __future__ import annotations

import json
import os
import re
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import httpx

PROMPTS_DIR = Path(__file__).resolve().parents[1] / "prompts"
ARBITER_PROMPT_FILE = PROMPTS_DIR / "arbiter_verify.txt"
ARBITER_BOUNDED_ADD_PROMPT_FILE = PROMPTS_DIR / "arbiter_verify_bounded_add.txt"

DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash-lite"

DEFAULT_VERTEX_LOCATION = "us-central1"
DEFAULT_VERTEX_MODEL = "google/gemini-2.5-flash-lite"

DEFAULT_DEEPSEEK_BASE_URL = "https://api.deepseek.com/v1"
DEFAULT_DEEPSEEK_MODEL = "deepseek-chat"

VALID_ACTIONS = {"ACCEPT", "REJECT", "FIX", "UNCERTAIN"}


class ArbiterNotConfigured(Exception):
    def __init__(self, message: str = "Chưa cấu hình xác thực cho LLM Arbiter.") -> None:
        self.message = message
        super().__init__(message)


class ArbiterError(Exception):
    def __init__(self, message: str) -> None:
        self.message = message
        super().__init__(message)


@dataclass(frozen=True)
class ProviderEndpoint:
    provider: str  # vertex_adc | gemini | deepseek | openai_compat | mock
    base_url: str
    api_key: str
    model: str
    auth_mode: str = "api_key"  # api_key | adc
    project_id: str = ""
    location: str = ""


def _build_vertex_openai_base_url(project_id: str, location: str) -> str:
    loc = (location or DEFAULT_VERTEX_LOCATION).strip()
    proj = project_id.strip()
    if not proj:
        return ""
    host = "aiplatform.googleapis.com" if loc == "global" else f"{loc}-aiplatform.googleapis.com"
    return f"https://{host}/v1/projects/{proj}/locations/{loc}/endpoints/openapi"


def _normalize_vertex_model(model: str) -> str:
    cleaned = (model or DEFAULT_VERTEX_MODEL).strip()
    if "/" not in cleaned:
        return f"google/{cleaned}"
    return cleaned


_ADC_LOCK = threading.Lock()
_ADC_CACHED_CREDS: Any = None


def get_adc_access_token() -> str:
    """Lấy OAuth2 Bearer Token từ Application Default Credentials (ADC) có cache trong RAM."""
    global _ADC_CACHED_CREDS
    try:
        import google.auth  # type: ignore[import-untyped]
        from google.auth.transport.requests import Request  # type: ignore[import-untyped]

        with _ADC_LOCK:
            if _ADC_CACHED_CREDS is None:
                _ADC_CACHED_CREDS, _ = google.auth.default(
                    scopes=["https://www.googleapis.com/auth/cloud-platform"]
                )
            if not _ADC_CACHED_CREDS.valid or not _ADC_CACHED_CREDS.token:
                _ADC_CACHED_CREDS.refresh(Request())
            if _ADC_CACHED_CREDS.token:
                return str(_ADC_CACHED_CREDS.token)
    except Exception:
        pass

    try:
        proc = subprocess.run(
            ["gcloud", "auth", "application-default", "print-access-token"],
            capture_output=True,
            text=True,
            check=False,
            timeout=15,
        )
        token = (proc.stdout or "").strip()
        if proc.returncode == 0 and token:
            return token
    except Exception:
        pass

    raise ArbiterNotConfigured(
        "Chưa lấy được ADC access token cho Vertex AI. "
        "Hãy chạy: `gcloud auth application-default login` và đặt `VERTEX_PROJECT_ID` trong .env."
    )


@dataclass(frozen=True)
class ArbiterConfig:
    mode: str  # live | mock
    primary: ProviderEndpoint
    backup: ProviderEndpoint | None = None
    timeout_s: float = 60.0

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "ArbiterConfig":
        source = env if env is not None else os.environ
        mode = (source.get("ARBITER_MODE") or "live").strip().lower()
        if mode not in {"live", "mock"}:
            mode = "live"

        provider = (source.get("ARBITER_PROVIDER") or "vertex_adc").strip().lower()
        timeout_s = float(source.get("ARBITER_TIMEOUT_S") or "60")

        vertex_project = (
            source.get("VERTEX_PROJECT_ID") or source.get("GOOGLE_CLOUD_PROJECT") or ""
        ).strip()
        vertex_location = (source.get("VERTEX_LOCATION") or DEFAULT_VERTEX_LOCATION).strip()
        vertex_model = _normalize_vertex_model(
            source.get("VERTEX_ARBITER_MODEL") or DEFAULT_VERTEX_MODEL
        )
        vertex_ep = ProviderEndpoint(
            provider="vertex_adc",
            base_url=_build_vertex_openai_base_url(vertex_project, vertex_location),
            api_key="",
            model=vertex_model,
            auth_mode="adc",
            project_id=vertex_project,
            location=vertex_location,
        )

        gemini_key = (source.get("GEMINI_API_KEY") or "").strip()
        gemini_ep = ProviderEndpoint(
            provider="gemini",
            base_url=(source.get("GEMINI_BASE_URL") or DEFAULT_GEMINI_BASE_URL).rstrip("/"),
            api_key=gemini_key,
            model=(source.get("GEMINI_ARBITER_MODEL") or DEFAULT_GEMINI_MODEL).strip(),
            auth_mode="api_key",
        )

        deepseek_key = (source.get("DEEPSEEK_API_KEY") or "").strip()
        deepseek_ep = ProviderEndpoint(
            provider="deepseek",
            base_url=(source.get("DEEPSEEK_BASE_URL") or DEFAULT_DEEPSEEK_BASE_URL).rstrip("/"),
            api_key=deepseek_key,
            model=(source.get("DEEPSEEK_ARBITER_MODEL") or DEFAULT_DEEPSEEK_MODEL).strip(),
            auth_mode="api_key",
        )

        if provider in {"vertex", "vertex_adc", "adc"}:
            primary = vertex_ep
            backup = deepseek_ep if deepseek_key else (gemini_ep if gemini_key else None)
        elif provider == "deepseek":
            primary = deepseek_ep
            backup = vertex_ep if vertex_project else (gemini_ep if gemini_key else None)
        else:
            primary = gemini_ep
            backup = deepseek_ep if deepseek_key else None

        return cls(mode=mode, primary=primary, backup=backup, timeout_s=timeout_s)


def build_verify_prompt(
    text: str,
    verified_entities: Sequence[Mapping[str, Any]],
    arbiter_entities: Sequence[Mapping[str, Any]],
    arbiter_relations: Sequence[Mapping[str, Any]],
    *,
    db_reference: Mapping[str, Any] | None = None,
) -> str:
    template = ARBITER_PROMPT_FILE.read_text(encoding="utf-8")
    db_ref_str = (
        json.dumps(dict(db_reference), ensure_ascii=False)
        if db_reference
        else "(Không sử dụng tập mẫu đối chiếu từ CSDL)"
    )
    return (
        template.replace("<<<TEXT>>>", text)
        .replace("<<<DB_REFERENCE_CONTEXT>>>", db_ref_str)
        .replace("<<<VERIFIED_ENTITIES>>>", json.dumps(list(verified_entities), ensure_ascii=False))
        .replace("<<<ARBITER_ENTITIES>>>", json.dumps(list(arbiter_entities), ensure_ascii=False))
        .replace("<<<ARBITER_RELATIONS>>>", json.dumps(list(arbiter_relations), ensure_ascii=False))
    )


def build_verify_bounded_add_prompt(
    text: str,
    verified_entities: Sequence[Mapping[str, Any]],
    arbiter_entities: Sequence[Mapping[str, Any]],
    arbiter_relations: Sequence[Mapping[str, Any]],
    *,
    hitl_entities: Sequence[Mapping[str, Any]] | None = None,
    db_reference: Mapping[str, Any] | None = None,
    trigger_reason: str = "",
    max_add_entities: int = 6,
    max_add_relations: int = 6,
) -> str:
    template = ARBITER_BOUNDED_ADD_PROMPT_FILE.read_text(encoding="utf-8")
    db_ref_str = (
        json.dumps(dict(db_reference), ensure_ascii=False)
        if db_reference
        else "(Không sử dụng tập mẫu đối chiếu từ CSDL)"
    )
    return (
        template.replace("<<<BOUNDED_ADD_TRIGGER_REASON>>>", trigger_reason or "Mật độ thực thể thấp hoặc tỷ lệ HITL cao")
        .replace("<<<MAX_ADD_ENTITIES>>>", str(max(0, int(max_add_entities))))
        .replace("<<<MAX_ADD_RELATIONS>>>", str(max(0, int(max_add_relations))))
        .replace("<<<TEXT>>>", text)
        .replace("<<<DB_REFERENCE_CONTEXT>>>", db_ref_str)
        .replace("<<<VERIFIED_ENTITIES>>>", json.dumps(list(verified_entities), ensure_ascii=False))
        .replace("<<<ARBITER_ENTITIES>>>", json.dumps(list(arbiter_entities), ensure_ascii=False))
        .replace("<<<ARBITER_RELATIONS>>>", json.dumps(list(arbiter_relations), ensure_ascii=False))
        .replace("<<<HITL_ENTITIES>>>", json.dumps(list(hitl_entities or []), ensure_ascii=False))
    )


def _extract_json_object(content: str) -> dict[str, Any]:
    raw = content.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if not match:
            raise ArbiterError(f"Arbiter không trả JSON hợp lệ: {exc}") from exc
        try:
            parsed = json.loads(match.group(0))
        except json.JSONDecodeError as exc2:
            raise ArbiterError(f"Arbiter không trả JSON hợp lệ: {exc2}") from exc2
    if not isinstance(parsed, dict):
        raise ArbiterError("JSON gốc của Arbiter phải là object")
    return parsed


def _normalize_decisions(payload: Mapping[str, Any]) -> dict[str, Any]:
    ent_out: list[dict[str, Any]] = []
    for item in payload.get("entity_decisions") or []:
        if not isinstance(item, Mapping):
            continue
        action = str(item.get("action") or "UNCERTAIN").strip().upper()
        if action not in VALID_ACTIONS:
            action = "UNCERTAIN"
        ent_out.append({
            "local_id": str(item.get("local_id") or ""),
            "action": action,
            "fixed": item.get("fixed"),
            "reason": str(item.get("reason") or ""),
        })

    rel_out: list[dict[str, Any]] = []
    for item in payload.get("relation_decisions") or []:
        if not isinstance(item, Mapping):
            continue
        action = str(item.get("action") or "UNCERTAIN").strip().upper()
        if action not in VALID_ACTIONS:
            action = "UNCERTAIN"
        rel_out.append({
            "index": int(item.get("index", 0)),
            "action": action,
            "fixed": item.get("fixed"),
            "reason": str(item.get("reason") or ""),
        })

    added_ents: list[dict[str, Any]] = []
    for item in payload.get("added_entities") or []:
        if not isinstance(item, Mapping):
            continue
        cname = str(item.get("canonical_name") or "").strip()
        etype = str(item.get("entity_type") or "").strip()
        if not cname or not etype:
            continue
        added_ents.append({
            "local_id": str(item.get("local_id") or "").strip(),
            "entity_type": etype,
            "canonical_name": cname,
            "reason": str(item.get("reason") or ""),
        })

    added_rels: list[dict[str, Any]] = []
    for item in payload.get("added_relations") or []:
        if not isinstance(item, Mapping):
            continue
        hid = str(item.get("head_local_id") or "").strip()
        tid = str(item.get("tail_local_id") or "").strip()
        rtype = str(item.get("relation_type") or "").strip()
        quote = str(item.get("quote") or "").strip()
        if not hid or not tid or not rtype:
            continue
        added_rels.append({
            "head_local_id": hid,
            "relation_type": rtype,
            "tail_local_id": tid,
            "quote": quote,
            "role": item.get("role"),
            "place_role": item.get("place_role"),
            "reason": str(item.get("reason") or ""),
        })

    return {
        "entity_decisions": ent_out,
        "relation_decisions": rel_out,
        "added_entities": added_ents,
        "added_relations": added_rels,
    }


def _mock_verify(
    text: str,
    arbiter_entities: Sequence[Mapping[str, Any]],
    arbiter_relations: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    ent_decisions: list[dict[str, Any]] = []
    for idx, ent in enumerate(arbiter_entities):
        eid = str(ent.get("local_id") or ent.get("entity_id") or f"e{idx}")
        quote = ""
        canon = ent.get("canonical_name")
        if isinstance(canon, Mapping):
            quote = str(canon.get("quote") or canon.get("value") or "")
        else:
            quote = str(canon or ent.get("text") or ent.get("quote") or "")
        flags = tuple((ent.get("routing") or {}).get("hard_flags") or ent.get("hard_flags") or ())
        if "temporal_veto" in flags:
            action, reason = "UNCERTAIN", "Mock: có cờ temporal_veto cần chuyên gia HITL"
        elif quote and quote in text:
            action, reason = "ACCEPT", "Mock: khớp trích dẫn trong nguyên văn"
        else:
            action, reason = "REJECT", "Mock: không thấy minh chứng trong nguyên văn"
        ent_decisions.append({"local_id": eid, "action": action, "fixed": None, "reason": reason})

    rel_decisions: list[dict[str, Any]] = []
    for idx, rel in enumerate(arbiter_relations):
        quote = str(rel.get("quote") or "")
        flags = tuple((rel.get("routing") or {}).get("hard_flags") or rel.get("hard_flags") or ())
        if "temporal_veto" in flags or "ambiguous_alias" in flags:
            action, reason = "UNCERTAIN", "Mock: cờ xung đột cần HITL"
        elif quote and quote in text:
            action, reason = "ACCEPT", "Mock: quan hệ có trích dẫn nguyên văn"
        else:
            action, reason = "REJECT", "Mock: thiếu trích dẫn hợp lệ"
        rel_decisions.append({"index": idx, "action": action, "fixed": None, "reason": reason})

    return {
        "provider": "mock",
        "model": "mock",
        "entity_decisions": ent_decisions,
        "relation_decisions": rel_decisions,
        "added_entities": [],
        "added_relations": [],
    }


def _resolve_bearer_token(endpoint: ProviderEndpoint) -> str:
    if endpoint.auth_mode == "adc":
        if not endpoint.base_url:
            raise ArbiterNotConfigured(
                "Thiếu VERTEX_PROJECT_ID (hoặc GOOGLE_CLOUD_PROJECT) trong .env để gọi Vertex AI."
            )
        return get_adc_access_token()
    if not endpoint.api_key:
        raise ArbiterNotConfigured(
            f"Thiếu API key cho provider '{endpoint.provider}' "
            f"(đặt GEMINI_API_KEY hoặc DEEPSEEK_API_KEY trong .env)."
        )
    return endpoint.api_key


def _endpoint_ready(endpoint: ProviderEndpoint | None) -> bool:
    if endpoint is None:
        return False
    if endpoint.auth_mode == "adc":
        return bool(endpoint.base_url)
    return bool(endpoint.api_key)


def _call_openai_compat(endpoint: ProviderEndpoint, prompt: str, timeout_s: float) -> dict[str, Any]:
    token = _resolve_bearer_token(endpoint)
    url = endpoint.base_url + "/chat/completions"
    headers = {
        "Authorization": "Bearer " + token,
        "Content-Type": "application/json",
    }
    body: dict[str, Any] = {
        "model": endpoint.model,
        "temperature": 0,
        "response_format": {"type": "json_object"},
        "messages": [
            {
                "role": "system",
                "content": "Bạn là LLM Arbiter sử học Việt Nam. Chỉ trả JSON hợp lệ theo schema.",
            },
            {"role": "user", "content": prompt},
        ],
    }
    if "gemini-3" in endpoint.model.lower():
        body["reasoning_effort"] = "low"
    last_err: Exception | None = None
    response: httpx.Response | None = None
    for attempt in range(3):
        try:
            with httpx.Client(timeout=timeout_s) as client:
                response = client.post(url, headers=headers, json=body)
            if response.status_code not in {429, 500, 502, 503, 504}:
                break
            last_err = ArbiterError(
                f"{endpoint.provider} HTTP {response.status_code}: {response.text[:400]}"
            )
        except httpx.HTTPError as exc:
            last_err = ArbiterError(f"Lỗi mạng khi gọi {endpoint.provider}: {exc}")
            response = None
        if attempt < 2:
            time.sleep(1.5 * (2 ** attempt))

    if response is None:
        assert last_err is not None
        raise last_err
    if response.status_code >= 400:
        raise ArbiterError(
            f"{endpoint.provider} HTTP {response.status_code}: {response.text[:400]}"
        )
    try:
        payload = response.json()
        content = payload["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
        raise ArbiterError(f"Phản hồi {endpoint.provider} không đúng dạng Chat Completions") from exc

    normalized = _normalize_decisions(_extract_json_object(str(content)))
    raw_usage = payload.get("usage") if isinstance(payload, Mapping) else None
    usage = {
        "prompt_tokens": int((raw_usage or {}).get("prompt_tokens", 0) or 0),
        "completion_tokens": int((raw_usage or {}).get("completion_tokens", 0) or 0),
        "total_tokens": int((raw_usage or {}).get("total_tokens", 0) or 0),
    }
    return {
        "provider": endpoint.provider,
        "model": endpoint.model,
        "usage": usage,
        **normalized,
    }


def verify_candidates(
    text: str,
    verified_entities: Sequence[Mapping[str, Any]],
    arbiter_entities: Sequence[Mapping[str, Any]],
    arbiter_relations: Sequence[Mapping[str, Any]],
    *,
    config: ArbiterConfig | None = None,
    db_reference: Mapping[str, Any] | None = None,
    allow_bounded_add: bool = False,
    hitl_entities: Sequence[Mapping[str, Any]] | None = None,
    bounded_add_reason: str = "",
    max_add_entities: int = 6,
    max_add_relations: int = 6,
) -> dict[str, Any]:
    """Hậu kiểm các ứng viên mơ hồ (Verify-Only mặc định; hỗ trợ opt-in Selective Bounded-ADD cho F1_ver4).

    Ưu tiên gọi `config.primary` (mặc định Vertex AI ADC); nếu lỗi và `config.backup`
    (ví dụ DeepSeek) đã được cấu hình thì tự động fallback.
    """
    if not arbiter_entities and not arbiter_relations and not allow_bounded_add:
        return {
            "provider": "skipped",
            "model": "",
            "entity_decisions": [],
            "relation_decisions": [],
            "added_entities": [],
            "added_relations": [],
        }

    cfg = config or ArbiterConfig.from_env()
    if cfg.mode == "mock":
        return _mock_verify(text, arbiter_entities, arbiter_relations)

    if allow_bounded_add:
        prompt = build_verify_bounded_add_prompt(
            text,
            verified_entities,
            arbiter_entities,
            arbiter_relations,
            hitl_entities=hitl_entities,
            db_reference=db_reference,
            trigger_reason=bounded_add_reason,
            max_add_entities=max_add_entities,
            max_add_relations=max_add_relations,
        )
    else:
        prompt = build_verify_prompt(
            text,
            verified_entities,
            arbiter_entities,
            arbiter_relations,
            db_reference=db_reference,
        )
    try:
        return _call_openai_compat(cfg.primary, prompt, cfg.timeout_s)
    except (ArbiterNotConfigured, ArbiterError) as primary_exc:
        if _endpoint_ready(cfg.backup):
            assert cfg.backup is not None
            return _call_openai_compat(cfg.backup, prompt, cfg.timeout_s)
        raise primary_exc
