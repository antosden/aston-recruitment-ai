"""Persist evaluation snapshots in PostgreSQL and original résumés in S3."""

import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import unquote
from uuid import uuid4

import boto3
import psycopg
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError
from psycopg import sql
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from .resume_import import DOCX_TYPE, PDF_TYPE

HISTORY_PAGE_SIZE = 30
EXTENSIONS = {DOCX_TYPE: ".docx", PDF_TYPE: ".pdf"}
SCHEMA_FILE = Path(__file__).with_name("storage.sql")

MATCH_DETAILS = """
    SELECT m.id, m.created_at, m.model_version, m.threshold_mode, m.card, m.notice,
           r.id AS resume_version_id, r.catalogue_id AS candidate_catalogue_id, r.fields AS resume_fields,
           v.id AS vacancy_version_id, v.catalogue_id AS vacancy_catalogue_id, v.fields AS vacancy_fields,
           f.filename AS original_filename
    FROM match_results m
    JOIN resume_versions r ON r.id = m.resume_version_id
    JOIN vacancy_versions v ON v.id = m.vacancy_version_id
    LEFT JOIN resume_files f ON f.id = r.file_id AND f.ready
    WHERE m.id = %s
"""


class ArchiveUnavailable(RuntimeError):
    pass


class UnknownResumeFile(ValueError):
    pass


def original_filename(encoded_name, content_type):
    extension = EXTENSIONS[content_type]
    name = unquote(encoded_name[:1024]).replace("\\", "/").rsplit("/", 1)[-1]
    name = "".join(char for char in name if char.isprintable()).strip(" .")
    if name.casefold().endswith(extension):
        name = name[:-len(extension)]
    return (name[:120].strip(" .") or "resume") + extension


def _fingerprint(catalogue_id, fields, file_id=None):
    snapshot = json.dumps([catalogue_id, fields, str(file_id) if file_id else None],
                          sort_keys=True, ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(snapshot.encode("utf-8")).hexdigest()


def _save_version(conn, table, catalogue_id, fields, *, file_id=None):
    fingerprint = _fingerprint(catalogue_id, fields, file_id)
    values = {"id": uuid4(), "fingerprint": fingerprint, "catalogue_id": catalogue_id, "fields": Jsonb(fields)}
    if table == "resume_versions":
        values["file_id"] = file_id
    insert = sql.SQL(
        "INSERT INTO {} ({}) VALUES ({}) ON CONFLICT (fingerprint) DO NOTHING RETURNING id"
    ).format(
        sql.Identifier(table),
        sql.SQL(", ").join(map(sql.Identifier, values)),
        sql.SQL(", ").join(sql.Placeholder() for _ in values),
    )
    row = conn.execute(insert, tuple(values.values())).fetchone()
    if row is None:
        query = sql.SQL("SELECT id FROM {} WHERE fingerprint = %s").format(sql.Identifier(table))
        row = conn.execute(query, (fingerprint,)).fetchone()
    return row["id"]


def _match_result(row):
    return {
        "card": row["card"],
        "notice": row["notice"],
        "mode": "catalog" if row["candidate_catalogue_id"] and row["vacancy_catalogue_id"] else "custom",
        "saved": {
            "id": str(row["id"]),
            "created_at": row["created_at"].isoformat(),
            "model_version": row["model_version"],
            "threshold_mode": row["threshold_mode"],
            "resume": {
                "version_id": str(row["resume_version_id"]),
                "catalogue_id": row["candidate_catalogue_id"],
                "fields": row["resume_fields"],
                "original_filename": row["original_filename"],
            },
            "vacancy": {
                "version_id": str(row["vacancy_version_id"]),
                "catalogue_id": row["vacancy_catalogue_id"],
                "fields": row["vacancy_fields"],
            },
        },
    }


class Archive:
    def __init__(self, database, s3, bucket):
        self.database = database
        self.s3 = s3
        self.bucket = bucket

    @classmethod
    def from_env(cls):
        host = os.getenv("RECRUITMENT_DB_HOST")
        if not host:
            return None
        database = {
            "host": host,
            "dbname": os.environ["RECRUITMENT_DB_NAME"],
            "user": os.environ["RECRUITMENT_DB_USER"],
            "password": os.environ["RECRUITMENT_DB_PASSWORD"],
        }
        s3 = boto3.client(
            "s3", endpoint_url=os.environ["RECRUITMENT_S3_ENDPOINT"],
            aws_access_key_id=os.environ["RECRUITMENT_S3_ACCESS_KEY"],
            aws_secret_access_key=os.environ["RECRUITMENT_S3_SECRET_KEY"],
            region_name=os.getenv("RECRUITMENT_S3_REGION", "us-east-1"),
            config=Config(
                signature_version="s3v4", s3={"addressing_style": "path"},
                connect_timeout=3, read_timeout=15, retries={"total_max_attempts": 2, "mode": "standard"},
                request_checksum_calculation="when_required", response_checksum_validation="when_required",
            ),
        )
        return cls(database, s3, os.environ["RECRUITMENT_S3_BUCKET"])

    @contextmanager
    def _connection(self):
        try:
            with psycopg.connect(**self.database, connect_timeout=5, row_factory=dict_row) as conn:
                yield conn
        except psycopg.Error as error:
            raise ArchiveUnavailable("PostgreSQL временно недоступен.") from error

    def _s3_request(self, operation, **kwargs):
        try:
            return operation(Bucket=self.bucket, **kwargs)
        except (BotoCoreError, ClientError) as error:
            raise ArchiveUnavailable("Хранилище исходных резюме временно недоступно.") from error

    def initialize(self):
        with self._connection() as conn:
            conn.execute("SELECT pg_advisory_xact_lock(619571032)")
            conn.execute(SCHEMA_FILE.read_text(encoding="utf-8"))
        self._s3_request(self.s3.head_bucket)

    def save_original(self, body, content_type, filename):
        digest = hashlib.sha256(body).hexdigest()
        key = f"resumes/{digest}{EXTENSIONS[content_type]}"
        # Keep a pending row before the network write. A retry of the same
        # upload can safely complete it without creating an untracked object.
        with self._connection() as conn:
            file_record = conn.execute(
                """
                INSERT INTO resume_files (id, object_key, filename, content_type, size_bytes)
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (object_key, filename) DO UPDATE SET object_key = EXCLUDED.object_key
                RETURNING id, ready
                """,
                (uuid4(), key, filename, content_type, len(body)),
            ).fetchone()
        if not file_record["ready"]:
            self._s3_request(self.s3.put_object, Key=key, Body=body, ContentType=content_type)
            with self._connection() as conn:
                conn.execute("UPDATE resume_files SET ready = true WHERE id = %s", (file_record["id"],))
        return {"id": str(file_record["id"]), "filename": filename}

    def save_match(self, card, notice, candidate, vacancy, *, strict, model_version, file_id=None):
        with self._connection() as conn:
            if file_id is not None:
                file_exists = conn.execute(
                    "SELECT id FROM resume_files WHERE id = %s AND ready", (file_id,),
                ).fetchone()
                if file_exists is None:
                    raise UnknownResumeFile("Исходный файл не найден. Загрузите резюме повторно.")
            resume_version = _save_version(conn, "resume_versions", *candidate, file_id=file_id)
            vacancy_version = _save_version(conn, "vacancy_versions", *vacancy)
            match_id = uuid4()
            conn.execute(
                """
                INSERT INTO match_results (
                    id, resume_version_id, vacancy_version_id, model_version,
                    score, threshold, threshold_mode, decision, card, notice
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (match_id, resume_version, vacancy_version, model_version, card["score"], card["threshold"],
                 "strict" if strict else "f1", card["decision"], Jsonb(card), notice),
            )
            result = _match_result(conn.execute(MATCH_DETAILS, (match_id,)).fetchone())
        return result

    def history(self, before=None):
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT m.id, m.created_at, m.score, m.threshold, m.threshold_mode, m.decision,
                       m.card->>'candidate_id' AS candidate_id, m.card->>'vacancy_id' AS vacancy_id,
                       m.card->>'vacancy_title' AS vacancy_title,
                       coalesce(r.fields->>'position', r.fields->>'current_position') AS candidate_position
                FROM match_results m
                JOIN resume_versions r ON r.id = m.resume_version_id
                WHERE %s::uuid IS NULL OR (m.created_at, m.id) < (
                    SELECT created_at, id FROM match_results WHERE id = %s
                )
                ORDER BY m.created_at DESC, m.id DESC
                LIMIT %s
                """,
                (before, before, HISTORY_PAGE_SIZE + 1),
            ).fetchall()
        items = [
            {**row, "id": str(row["id"]), "created_at": row["created_at"].isoformat()}
            for row in rows[:HISTORY_PAGE_SIZE]
        ]
        return {"items": items, "next_cursor": items[-1]["id"] if len(rows) > HISTORY_PAGE_SIZE else None}

    def get_match(self, match_id):
        with self._connection() as conn:
            row = conn.execute(MATCH_DETAILS, (match_id,)).fetchone()
        return _match_result(row) if row is not None else None

    def get_original(self, match_id):
        with self._connection() as conn:
            file_record = conn.execute(
                """
                SELECT f.object_key, f.filename, f.content_type, f.size_bytes
                FROM match_results m
                JOIN resume_versions r ON r.id = m.resume_version_id
                JOIN resume_files f ON f.id = r.file_id AND f.ready
                WHERE m.id = %s
                """,
                (match_id,),
            ).fetchone()
        if file_record is None:
            return None
        result = self._s3_request(self.s3.get_object, Key=file_record["object_key"])
        if result["ContentLength"] != file_record["size_bytes"]:
            result["Body"].close()
            raise ArchiveUnavailable("Файл в хранилище изменился.")
        return file_record, result["Body"]
