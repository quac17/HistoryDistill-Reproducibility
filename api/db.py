# -*- coding: utf-8 -*-
"""Biến môi trường và kết nối PostgreSQL / Neo4j dùng chung cho API, services và scripts."""
from __future__ import annotations

import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = ROOT / ".env"
ENV_EXAMPLE = ROOT / ".env.example"


class DatabaseDown(Exception):
    def __init__(self, message: str) -> None:
        self.message = message
        super().__init__(message)


def load_env() -> None:
    if not ENV_FILE.is_file() and ENV_EXAMPLE.is_file():
        shutil.copyfile(ENV_EXAMPLE, ENV_FILE)
    if not ENV_FILE.is_file():
        return
    for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


def env(name: str) -> str:
    load_env()
    value = os.environ.get(name)
    if not value:
        raise SystemExit("Thiếu biến %s trong %s" % (name, ENV_FILE))
    return value


def postgres_conninfo() -> str:
    load_env()
    host = (os.environ.get("POSTGRES_HOST") or "localhost").strip()
    return (
        "host=%s port=%s dbname=%s user=%s password=%s"
        % (host, env("POSTGRES_PORT"), env("POSTGRES_DB"), env("POSTGRES_USER"), env("POSTGRES_PASSWORD"))
    )


def neo4j_driver():
    from neo4j import GraphDatabase

    load_env()
    host = (os.environ.get("NEO4J_HOST") or "localhost").strip()
    return GraphDatabase.driver(
        "bolt://%s:%s" % (host, env("NEO4J_BOLT_PORT")),
        auth=(env("NEO4J_USER"), env("NEO4J_PASSWORD")),
    )


def postgres_ok() -> bool:
    try:
        import psycopg

        with psycopg.connect(postgres_conninfo(), connect_timeout=3) as conn:
            conn.execute("SELECT 1")
        return True
    except (Exception, SystemExit):
        return False


def neo4j_ok() -> bool:
    driver = neo4j_driver()
    try:
        driver.verify_connectivity()
        return True
    except Exception:
        return False
    finally:
        driver.close()


def require_databases() -> None:
    if not postgres_ok() or not neo4j_ok():
        raise DatabaseDown("PostgreSQL hoặc Neo4j chưa sẵn sàng. Chạy yarn init_db trước.")


def postgres():
    import psycopg
    from psycopg.rows import dict_row

    return psycopg.connect(postgres_conninfo(), connect_timeout=3, row_factory=dict_row)
