# -*- coding: utf-8 -*-
"""Kiểm ca nhãn trích xuất, chia train / eval / test, và chuyển ca sang JSON trích xuất để nạp."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from pydantic import ValidationError

from eval.gold_models import ExtractGoldCase
from schema.catalogs import RELATION_PAIRS
from schema.extract import ExtractionResult

META_KEYS = (
    "draft",
    "chunk_id",
    "origin",
    "source_dir",
    "source_title",
    "context_envelope",
    "standoff_mentions",
    "citation",
    "pool_status",
    "word_count",
    "annotation_meta",
)
SPLITS = ("train", "eval", "test")
RATIOS = {"train": 0.70, "eval": 0.15, "test": 0.15}


def gold_part(case: dict) -> dict:
    """Ca bỏ trường mô tả nguồn, đúng dạng bộ chấm đọc."""
    return {key: value for key, value in case.items() if key not in META_KEYS and key != "prediction"}


def case_checksum(case: dict) -> str:
    payload = json.dumps(gold_part(case), ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _local_ids(case: dict) -> list[str]:
    return [entity.get("local_id") or "e%d" % index for index, entity in enumerate(case["entities"], 1)]


def to_extraction(case: dict) -> dict:
    """Ca nhãn sang JSON trích xuất. Chủ thể ở DRAFT, chưa có mã mờ."""
    text = case["text"]
    entities = []
    for local_id, entity in zip(_local_ids(case), case["entities"]):
        start, end = entity["start"], entity["end"]
        quote = text[start:end]
        entities.append({
            "local_id": local_id,
            "entity_type": entity["entity_type"],
            "canonical_name": {"value": entity["canonical_name"], "quote": quote, "start": start, "end": end},
            "verification_status": "DRAFT",
            "aliases": [{
                "alias_name": entity["canonical_name"], "alias_type": "canonical",
                "quote": quote, "start": start, "end": end,
            }],
        })
    relations = []
    for relation in case.get("relations", []):
        row = {name: relation[name] for name in
               ("head_local_id", "relation_type", "tail_local_id", "quote", "start", "end")}
        for optional in ("role", "place_role", "title", "official_rank"):
            if relation.get(optional):
                row[optional] = relation[optional]
        relations.append(row)
    return {"entities": entities, "relations": relations}


def check_case(case: dict, *, require_draft: bool = False) -> list[str]:
    """Lỗi của một ca. Rỗng nghĩa là ca nạp và chấm được."""
    errors: list[str] = []
    if require_draft and case.get("draft") is not True:
        errors.append("thiếu draft")
    if "entity_id" in json.dumps(case, ensure_ascii=False):
        errors.append("có entity_id")
    try:
        ExtractGoldCase.model_validate(gold_part(case))
    except ValidationError as error:
        return errors + ["schema gold: %s" % item["msg"] for item in error.errors()]
    text = case["text"]
    types: dict[str, str] = {}
    for local_id, entity in zip(_local_ids(case), case["entities"]):
        if text[entity["start"]:entity["end"]] != entity["canonical_name"]:
            errors.append("tên lệch vị trí: %s" % entity["canonical_name"])
        types[local_id] = entity["entity_type"]
    for relation in case.get("relations", []):
        if text[relation["start"]:relation["end"]] != relation["quote"]:
            errors.append("câu dẫn lệch vị trí: %s" % relation["quote"][:40])
        pair = (types.get(relation["head_local_id"]), types.get(relation["tail_local_id"]))
        if pair not in RELATION_PAIRS.get(relation["relation_type"], ()):
            errors.append("sai cặp quan hệ %s: %s -> %s" % (relation["relation_type"], *pair))
    if errors:
        return errors
    try:
        ExtractionResult.model_validate(to_extraction(case))
    except ValidationError as error:
        errors.extend("schema trích xuất: %s" % item["msg"] for item in error.errors())
    return errors


def check_chunk_text(case: dict, root: Path) -> str | None:
    """Ca chỉ tới đoạn nguồn thì chữ phải trùng. Trả lỗi hoặc None."""
    source_dir, chunk_id = case.get("source_dir"), case.get("chunk_id")
    if not source_dir or not chunk_id:
        return None
    path = root / source_dir / "chunks.json"
    if not path.is_file():
        return "không thấy %s" % path
    chunks = json.loads(path.read_text(encoding="utf-8"))["chunks"]
    chunk = next((item for item in chunks if item["chunk_id"] == chunk_id), None)
    if chunk is None:
        return "không có đoạn %s trong %s" % (chunk_id, source_dir)
    if chunk["text"] != case["text"]:
        return "chữ của ca khác chữ đoạn %s" % chunk_id
    return None


def _order(case_id: str) -> str:
    return hashlib.sha256(case_id.encode("utf-8")).hexdigest()


def split_counts(total: int) -> dict[str, int]:
    held = 0 if total < 3 else max(1, round(total * RATIOS["eval"]))
    test = 0 if total < 3 else max(1, round(total * RATIOS["test"]))
    return {"train": total - held - test, "eval": held, "test": test}


def _case_labels(case: dict) -> set[str]:
    """Tập nhãn đa nhãn (loại quan hệ + loại thực thể) của một ca phục vụ chia phân tầng."""
    labels: set[str] = set()
    for rel in case.get("relations", []):
        rtype = rel.get("relation_type")
        if rtype:
            labels.add(f"REL:{rtype}")
    for ent in case.get("entities", []):
        etype = ent.get("entity_type")
        if etype:
            labels.add(f"ENT:{etype}")
    return labels


def split_cases(cases: list[dict]) -> dict[str, list[dict]]:
    """Chia phân tầng đa nhãn (Iterative Stratification) giữ đúng số lượng từng `origin` và tất định theo mã ca."""
    by_origin: dict[str, list[dict]] = {}
    for case in cases:
        by_origin.setdefault(case.get("origin", ""), []).append(case)

    remaining_cap: dict[str, dict[str, int]] = {}
    pool_by_id: dict[str, dict] = {}
    origin_of_id: dict[str, str] = {}
    labels_of_id: dict[str, set[str]] = {}

    for origin in sorted(by_origin):
        ordered = sorted(by_origin[origin], key=lambda item: _order(item["case_id"]))
        remaining_cap[origin] = dict(split_counts(len(ordered)))
        for item in ordered:
            cid = item["case_id"]
            pool_by_id[cid] = item
            origin_of_id[cid] = origin
            labels_of_id[cid] = _case_labels(item)

    global_label_freq: dict[str, int] = {}
    for cid, lbls in labels_of_id.items():
        for lbl in lbls:
            global_label_freq[lbl] = global_label_freq.get(lbl, 0) + 1

    desired_label_quota: dict[str, dict[str, float]] = {}
    assigned_label_count: dict[str, dict[str, int]] = {name: {} for name in SPLITS}
    for lbl, total_cnt in global_label_freq.items():
        desired_label_quota[lbl] = {name: total_cnt * RATIOS[name] for name in SPLITS}

    result: dict[str, list[dict]] = {name: [] for name in SPLITS}
    unassigned: set[str] = set(pool_by_id.keys())

    def _choose_split_for_case(cid: str, focus_lbl: str | None) -> str:
        origin = origin_of_id[cid]
        caps = remaining_cap[origin]
        avail = [s for s in ("train", "eval", "test") if caps[s] > 0]
        if len(avail) == 1:
            return avail[0]

        lbls = labels_of_id[cid]
        # Quy tắc chống 0-shot: nếu ca chứa bất kỳ nhãn nào chưa từng có trong train và train còn chỗ -> ưu tiên train
        if "train" in avail:
            for lbl in lbls:
                if assigned_label_count["train"].get(lbl, 0) == 0:
                    return "train"

        # Nếu nhãn trọng tâm đã có ở train và có tổng >= 2 mẫu nhưng chưa có ở eval/test -> phân bổ cho eval hoặc test
        if focus_lbl and global_label_freq.get(focus_lbl, 0) >= 2:
            if "eval" in avail and assigned_label_count["eval"].get(focus_lbl, 0) == 0:
                return "eval"
            if "test" in avail and assigned_label_count["test"].get(focus_lbl, 0) == 0 and global_label_freq[focus_lbl] >= 3:
                return "test"

        best_split = avail[0]
        best_score = -1e9
        for s in avail:
            deficit = sum(desired_label_quota[l][s] - assigned_label_count[s].get(l, 0) for l in lbls)
            cap_ratio = caps[s] / max(1, sum(caps.values()))
            score = deficit + 0.25 * cap_ratio
            if score > best_score:
                best_score = score
                best_split = s
        return best_split

    while unassigned:
        # Tìm nhãn hiếm nhất trong các ca chưa gán
        rem_label_cases: dict[str, list[str]] = {}
        for cid in unassigned:
            for lbl in labels_of_id[cid]:
                rem_label_cases.setdefault(lbl, []).append(cid)

        if rem_label_cases:
            # Ưu tiên nhãn REL: trước ENT:, sau đó xét độ hiếm còn lại
            rarest_lbl = min(
                rem_label_cases.keys(),
                key=lambda l: (0 if l.startswith("REL:") else 1, len(rem_label_cases[l]), global_label_freq[l], l),
            )
            candidates = sorted(
                rem_label_cases[rarest_lbl],
                key=lambda cid: (_order(cid), cid),
            )
            chosen_cid = candidates[0]
            chosen_split = _choose_split_for_case(chosen_cid, rarest_lbl)
        else:
            chosen_cid = min(unassigned, key=lambda cid: (_order(cid), cid))
            chosen_split = _choose_split_for_case(chosen_cid, None)

        unassigned.remove(chosen_cid)
        origin = origin_of_id[chosen_cid]
        remaining_cap[origin][chosen_split] -= 1
        result[chosen_split].append(pool_by_id[chosen_cid])
        for lbl in labels_of_id[chosen_cid]:
            assigned_label_count[chosen_split][lbl] = assigned_label_count[chosen_split].get(lbl, 0) + 1

    for name in SPLITS:
        result[name].sort(key=lambda item: (item.get("origin", ""), item["case_id"]))
    return result


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    path.write_text(body, encoding="utf-8", newline="\n")
