# -*- coding: utf-8 -*-
"""Tách đoạn và giải đại từ theo kiến trúc 3 lớp Standoff Context Envelope."""
from __future__ import annotations

from pipeline.chunking import split_document
from pipeline.pronouns import resolve_document_pronouns


def chunk_document(text: str, source_title: str) -> list[dict]:
    records = split_document(text, source_title)
    resolve_document_pronouns(records)
    items = []
    for record in records:
        items.append({
            "chunk_id": record["chunk_id"],
            "chunk_index": record["chunk_index"],
            "source_title": record["source_title"],
            "text": record["text"],
            "word_count": record["word_count"],
            "role": record["role"],
            "parent_chunk_id": record["parent_chunk_id"],
            "context_envelope": record.get("context_envelope", {}),
            "pronouns": record.get("pronouns", []),
        })
    return items
