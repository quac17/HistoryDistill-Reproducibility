# -*- coding: utf-8 -*-
"""Chuẩn hóa thời gian và đơn vị đo cho API."""
from __future__ import annotations

from typing import Any

from pipeline.normalize import normalize_passage


def normalize_text(text: str) -> dict[str, Any]:
    return normalize_passage(text)
