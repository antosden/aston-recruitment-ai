"""Inference API and optional standalone web interface."""

import hashlib
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import quote
from uuid import UUID

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.background import BackgroundTask
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.requests import ClientDisconnect

from .card import has_protected_text
from .custom_pair import InvalidCustomPair
from .llm import ChatCompletions
from .recruiter_chat import (
    MAX_PREVIOUS_TURNS, MAX_QUESTION_LENGTH,
    ChatSessions, answer_question, match_facts,
)
from .resume_import import DOCX_TYPE, MAX_UPLOAD_BYTES, PDF_TYPE, InvalidResume, extract_candidate, read_resume
from .service import MODEL_PATH, OUTPUTS, RecruitmentService, UnknownPair
from .storage import Archive, ArchiveUnavailable, EXTENSIONS, UnknownResumeFile, original_filename

ASSET_DIR = Path(__file__).with_name("web_assets")
ASSETS = {
    "/": ("index.html", "text/html"),
    "/app.css": ("app.css", "text/css"),
    "/app.js": ("app.js", "text/javascript"),
}
SECURITY_HEADERS = {
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff",
    "Content-Security-Policy": "default-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'",
}
LLM_UNAVAILABLE = "Локальная LLM недоступна или вернула неполный ответ. Попробуйте ещё раз."
LLM_ERRORS = (OSError, ValueError, TypeError, KeyError, IndexError, RecursionError)


async def read_json(request: Request, limit: int) -> dict:
    content_type = request.headers.get("content-type", "").partition(";")[0].strip().lower()
    if content_type != "application/json":
        raise HTTPException(415, "Ожидается запрос в формате JSON.")
    try:
        length = request.headers.get("content-length")
        if length is not None and not 0 < int(length) <= limit:
            raise ValueError
        body = bytearray()
        async for chunk in request.stream():
            if len(body) + len(chunk) > limit:
                raise ValueError
            body.extend(chunk)
        data = json.loads(body)
        if not isinstance(data, dict) or type(data.get("strict", False)) is not bool:
            raise ValueError
    except (ValueError, RecursionError, ClientDisconnect):
        raise HTTPException(400, "Проверьте формат и размер запроса.") from None
    return data


async def read_resume_file(request):
    content_type = request.headers.get("content-type", "").partition(";")[0].strip().lower()
    if content_type not in {PDF_TYPE, DOCX_TYPE}:
        raise HTTPException(415, "Загрузите резюме в формате DOCX или PDF.")
    body = bytearray()
    try:
        if int(request.headers.get("content-length", "0")) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "Размер резюме не должен превышать 8 МБ.")
        async for chunk in request.stream():
            if len(body) + len(chunk) > MAX_UPLOAD_BYTES:
                raise HTTPException(413, "Размер резюме не должен превышать 8 МБ.")
            body.extend(chunk)
    except (ValueError, ClientDisconnect):
        raise HTTPException(400, "Не удалось загрузить файл.") from None
    if not body:
        raise HTTPException(400, "В файле нет данных.")
    return bytes(body), content_type


def chat_history(value):
    if not isinstance(value, list) or len(value) > MAX_PREVIOUS_TURNS:
        raise HTTPException(400, "Некорректная история чата.")
    history = []
    for turn in value:
        if not isinstance(turn, dict):
            raise HTTPException(400, "Некорректная история чата.")
        question = turn.get("question")
        if not (
            isinstance(question, str) and 0 < len(question.strip()) <= MAX_QUESTION_LENGTH
            and not has_protected_text(question)
        ):
            raise HTTPException(400, "Некорректная история чата.")
        history.append({"question": question.strip()})
    return history


def catalogue_id(value):
    if isinstance(value, str) and 0 < len(value.strip()) <= 24:
        return value.strip().upper()
    return None


def pair_source(data, field, label):
    id_field = f"{field}_id"
    if field in data and id_field not in data and isinstance(data[field], dict):
        return data[field]
    if id_field in data and field not in data:
        value = catalogue_id(data[id_field])
        if value is not None:
            return value
    raise HTTPException(400, f"Укажите ID или заполните данные {label}.")


def archive_id(value):
    try:
        return UUID(value)
    except (ValueError, TypeError, AttributeError):
        raise HTTPException(400, "Некорректный идентификатор записи.") from None


def create_app(service=None, provider=None, *, include_frontend=True, archive=None):
    local_provider = provider if getattr(provider, "is_local", False) is True else None

    @asynccontextmanager
    async def lifespan(app):
        app.state.service = service if service is not None else RecruitmentService()
        app.state.chats = ChatSessions()
        if archive is not None:
            await run_in_threadpool(archive.initialize)
            with MODEL_PATH.open("rb") as model:
                app.state.model_version = hashlib.file_digest(model, "sha256").hexdigest()
        if include_frontend:
            app.state.assets = {
                url: ((ASSET_DIR / filename).read_bytes(), media_type)
                for url, (filename, media_type) in ASSETS.items()
            }
        catalog = app.state.service.catalog()
        sample_path = OUTPUTS / "sample_cards.json"
        cards = json.loads(sample_path.read_text(encoding="utf-8"))["demo"] if sample_path.exists() else []
        catalog["examples"] = [
            {key: card[key] for key in ("candidate_id", "vacancy_id", "vacancy_title", "decision")}
            for card in cards
        ]
        catalog["local_llm"] = local_provider is not None
        catalog["archive_enabled"] = archive is not None
        app.state.catalog = catalog
        yield

    app = FastAPI(lifespan=lifespan, openapi_url=None, redirect_slashes=False)

    @app.middleware("http")
    async def add_security_headers(request, call_next):
        response = await call_next(request)
        response.headers.update(SECURITY_HEADERS)
        return response

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_error(_request, error):
        detail = "Страница не найдена." if error.status_code == 404 and error.detail == "Not Found" else error.detail
        return JSONResponse({"error": detail}, status_code=error.status_code, headers=error.headers)

    @app.exception_handler(ArchiveUnavailable)
    async def handle_archive_error(_request, error):
        return JSONResponse({"error": str(error)}, status_code=503)

    if include_frontend:
        @app.get("/")
        @app.get("/card")
        @app.get("/examples")
        @app.get("/architecture")
        @app.get("/history")
        async def page():
            body, media_type = app.state.assets["/"]
            return Response(body, media_type=media_type)

        @app.get("/app.css")
        @app.get("/app.js")
        async def asset(request: Request):
            body, media_type = app.state.assets[request.url.path]
            return Response(body, media_type=media_type)

    @app.get("/healthz")
    async def health():
        return {"status": "ok"}

    @app.get("/api/catalog")
    async def get_catalog():
        return JSONResponse(app.state.catalog)

    def attach_chat(result, vacancy=None, candidate=None):
        if local_provider is not None:
            if "saved" in result:
                # Reopen the exact inputs used for this score, even if the catalogue changes.
                vacancy = result["saved"]["vacancy"]["fields"]
                candidate = result["saved"]["resume"]["fields"]
            else:
                service = app.state.service
                vacancy = service.vacancy_version(vacancy)[1]
                candidate = service.resume_version(candidate)[1]
            result["chat_id"] = app.state.chats.add(match_facts(result["card"], vacancy, candidate))
        return result

    async def card_result(card, notice, candidate, vacancy, *, strict, file_id=None):
        service = app.state.service
        if archive is not None:
            try:
                stored = await run_in_threadpool(
                    archive.save_match, card, notice, service.resume_version(candidate),
                    service.vacancy_version(vacancy), strict=strict,
                    model_version=app.state.model_version, file_id=file_id,
                )
            except UnknownResumeFile as error:
                raise HTTPException(400, str(error)) from error
            return attach_chat(stored)
        return attach_chat({"card": card, "notice": notice}, vacancy, candidate)

    @app.post("/api/card")
    async def score_catalogue(request: Request):
        data = await read_json(request, 2048)
        candidate_id = catalogue_id(data.get("candidate_id"))
        vacancy_id = catalogue_id(data.get("vacancy_id"))
        strict = data.get("strict", False)
        if not candidate_id or not vacancy_id:
            raise HTTPException(400, "Укажите ID кандидата и вакансии.")
        try:
            card, notice = await run_in_threadpool(
                app.state.service.score, candidate_id, vacancy_id,
                strict=strict, provider=provider,
            )
        except UnknownPair as error:
            raise HTTPException(404, str(error)) from error
        return await card_result(card, notice, candidate_id, vacancy_id, strict=strict)

    @app.post("/api/card/custom")
    async def score_custom(request: Request):
        data = await read_json(request, 128 * 1024)
        candidate = pair_source(data, "candidate", "кандидата")
        vacancy = pair_source(data, "vacancy", "вакансии")
        strict = data.get("strict", False)
        file_id = None
        if data.get("resume_file_id") is not None:
            if isinstance(candidate, str):
                raise HTTPException(400, "Исходный файл можно приложить к своему резюме.")
            if archive is None:
                raise HTTPException(503, "Архив оценок недоступен.")
            file_id = archive_id(data["resume_file_id"])
        try:
            card, notice = await run_in_threadpool(
                app.state.service.score_custom, candidate, vacancy, strict=strict,
            )
        except InvalidCustomPair as error:
            raise HTTPException(400, str(error)) from error
        except UnknownPair as error:
            raise HTTPException(404, str(error)) from error
        return await card_result(card, notice, candidate, vacancy, strict=strict, file_id=file_id)

    def require_archive():
        if archive is None:
            raise HTTPException(503, "Для истории оценок запустите сервис с хранилищем.")
        return archive

    @app.get("/api/history")
    async def history(before: str | None = None):
        return await run_in_threadpool(require_archive().history, archive_id(before) if before else None)

    @app.get("/api/history/{match_id}")
    async def archived_match(match_id: str):
        result = await run_in_threadpool(require_archive().get_match, archive_id(match_id))
        if result is None:
            raise HTTPException(404, "Оценка не найдена в истории.")
        return attach_chat(result)

    @app.get("/api/history/{match_id}/resume")
    async def archived_resume(match_id: str):
        original = await run_in_threadpool(require_archive().get_original, archive_id(match_id))
        if original is None:
            raise HTTPException(404, "У этой оценки нет исходного файла резюме.")
        file_record, body = original
        media_type = file_record["content_type"]
        filename = quote(file_record["filename"], safe="")
        disposition = f"attachment; filename=resume{EXTENSIONS[media_type]}; filename*=UTF-8''{filename}"
        return StreamingResponse(
            body.iter_chunks(chunk_size=64 * 1024), media_type=media_type, background=BackgroundTask(body.close),
            headers={"Content-Disposition": disposition, "Content-Length": str(file_record["size_bytes"])},
        )

    @app.post("/api/card/chat")
    async def card_chat(request: Request):
        if local_provider is None:
            raise HTTPException(503, "Для чата запустите сервис с локальной LLM.")
        data = await read_json(request, 32 * 1024)
        token = data.get("chat_id")
        question = data.get("question")
        if not isinstance(question, str) or not 0 < len(question.strip()) <= MAX_QUESTION_LENGTH:
            raise HTTPException(400, f"Введите вопрос длиной до {MAX_QUESTION_LENGTH} символов.")
        if has_protected_text(question):
            raise HTTPException(400, "Задайте вопрос о профессиональных требованиях или оценке.")
        facts = app.state.chats.get(token) if isinstance(token, str) and len(token) == 32 else None
        if facts is None:
            raise HTTPException(410, "Сеанс чата истёк. Повторите оценку, чтобы задать вопрос по этой паре.")
        history = chat_history(data.get("history", []))
        try:
            return await run_in_threadpool(answer_question, local_provider, facts, question.strip(), history)
        except LLM_ERRORS as error:
            raise HTTPException(502, LLM_UNAVAILABLE) from error

    @app.post("/api/resume/extract")
    async def import_resume(request: Request):
        if local_provider is None:
            raise HTTPException(503, "Для разбора резюме запустите сервис с локальной LLM.")
        data, content_type = await read_resume_file(request)
        try:
            lines, details = await run_in_threadpool(read_resume, data, content_type)
        except InvalidResume as error:
            raise HTTPException(422, str(error)) from error
        try:
            candidate = await run_in_threadpool(extract_candidate, local_provider, lines)
        except LLM_ERRORS as error:
            raise HTTPException(502, LLM_UNAVAILABLE) from error
        result = {"candidate": candidate, **details}
        if archive is not None:
            filename = original_filename(request.headers.get("x-resume-name", ""), content_type)
            result["original"] = await run_in_threadpool(archive.save_original, data, content_type, filename)
        return result

    return app


def create_container_app():
    enabled = os.getenv("RECRUITMENT_LLM_ENABLED", "0")
    if enabled not in {"0", "1"}:
        raise ValueError("RECRUITMENT_LLM_ENABLED должен быть 0 или 1.")
    provider = ChatCompletions.from_env() if enabled == "1" else None
    return create_app(provider=provider, include_frontend=False, archive=Archive.from_env())


def serve(service, provider, port):
    uvicorn.run(create_app(service, provider), host="127.0.0.1", port=port, access_log=False)
