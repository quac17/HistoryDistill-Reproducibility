# -*- coding: utf-8 -*-
"""Ứng dụng FastAPI. OpenAPI tại /docs."""
from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from api.dto import ErrorResponse
from api.eval_routes import router as eval_router
from api.routes import router


def _validation_message(exc: RequestValidationError) -> str:
    parts = []
    for err in exc.errors():
        loc = ".".join(str(item) for item in err.get("loc", []) if item != "body")
        text = err.get("msg", "Sai schema")
        parts.append("%s: %s" % (loc, text) if loc else text)
    return "; ".join(parts) or "Sai schema"


def create_app() -> FastAPI:
    app = FastAPI(title="HistoryDistill", version="0.1.0")
    app.include_router(router)
    app.include_router(eval_router)

    @app.exception_handler(RequestValidationError)
    async def reject_schema(request: Request, exc: RequestValidationError) -> JSONResponse:
        del request
        body = ErrorResponse(code="schema", message=_validation_message(exc))
        return JSONResponse(status_code=422, content=body.model_dump())

    return app


app = create_app()
