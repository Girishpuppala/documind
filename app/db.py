"""Postgres + pgvector: connection pool and schema."""

import logging

import psycopg
from pgvector.psycopg import register_vector_async
from psycopg_pool import AsyncConnectionPool

from app.config import Settings

logger = logging.getLogger("documind.db")


def schema_sql(dim: int) -> str:
    return f"""
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    id SERIAL PRIMARY KEY,
    source TEXT UNIQUE NOT NULL,      -- file name or URL; re-ingesting the same source replaces it
    title TEXT NOT NULL,
    content_hash TEXT NOT NULL,       -- lets ingest skip files that haven't changed
    chunk_count INTEGER NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    owner TEXT,                       -- NULL: the shared library. Otherwise a visitor's private upload
    expires_at TIMESTAMPTZ            -- private uploads are deleted after this
);

CREATE TABLE IF NOT EXISTS chunks (
    id BIGSERIAL PRIMARY KEY,
    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    page INTEGER,
    section TEXT,                     -- heading path, e.g. "Volume 2 - ... › Part F - ... › Chapter 5 - ..."
    text TEXT NOT NULL,
    -- keyword search over the heading path and the text
    tsv TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', coalesce(section, '') || ' ' || text)) STORED,
    embedding VECTOR({dim}) NOT NULL                                           -- vector search
);

CREATE INDEX IF NOT EXISTS chunks_document_idx ON chunks (document_id);
CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON chunks USING GIN (tsv);
CREATE INDEX IF NOT EXISTS chunks_embedding_idx ON chunks USING hnsw (embedding vector_cosine_ops);

CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


# Indexes on columns added by a migration: run after the migrations, not with the tables.
POST_MIGRATION_SQL = """
CREATE INDEX IF NOT EXISTS documents_owner_idx ON documents (owner) WHERE owner IS NOT NULL;
"""


SCHEMA_VERSION = "3"

# Upgrades a database created by an earlier version of DocuMind, keeping its data.
MIGRATE_TO_2 = """
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS section TEXT;
ALTER TABLE chunks DROP COLUMN IF EXISTS tsv;
ALTER TABLE chunks ADD COLUMN tsv TSVECTOR
    GENERATED ALWAYS AS (to_tsvector('english', coalesce(section, '') || ' ' || text)) STORED;
CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON chunks USING GIN (tsv);
"""

# Version 3: private uploads (an owner and an expiry time per document).
MIGRATE_TO_3 = """
ALTER TABLE documents ADD COLUMN IF NOT EXISTS owner TEXT;
ALTER TABLE documents ADD COLUMN IF NOT EXISTS expires_at TIMESTAMPTZ;
"""

MIGRATIONS = [("2", MIGRATE_TO_2), ("3", MIGRATE_TO_3)]


class EmbeddingMismatch(Exception):
    pass


async def init_db(settings: Settings) -> AsyncConnectionPool:
    """Create tables if needed, check the embedding model matches, return a connection pool."""
    async with await psycopg.AsyncConnection.connect(settings.database_url, autocommit=True) as conn:
        await conn.execute(schema_sql(settings.embed_dim))
        rows = await (await conn.execute("SELECT key, value FROM meta")).fetchall()
        meta = dict(rows)
        if not meta:
            await conn.execute(
                "INSERT INTO meta (key, value) VALUES ('embed_model', %s), ('embed_dim', %s)",
                (settings.embed_model, str(settings.embed_dim)),
            )
        elif meta.get("embed_model") != settings.embed_model or meta.get("embed_dim") != str(settings.embed_dim):
            # Vectors from different models can't be compared, so refuse to mix them.
            raise EmbeddingMismatch(
                f"The database was built with embedding model {meta.get('embed_model')} "
                f"({meta.get('embed_dim')} dims), but the settings say {settings.embed_model} "
                f"({settings.embed_dim} dims). Change EMBED_MODEL/EMBED_DIM back, or reset the "
                f"database (python -m app.rag.ingest --reset) and ingest again."
            )

        current = int(meta.get("schema_version") or 1)
        for version, sql in MIGRATIONS:  # run only the upgrades this database hasn't had yet
            if current < int(version):
                logger.info("upgrading database schema to version %s", version)
                await conn.execute(sql)
                await conn.execute("INSERT INTO meta (key, value) VALUES ('schema_version', %s) "
                                   "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value", (version,))
        await conn.execute(POST_MIGRATION_SQL)

    async def configure(conn: psycopg.AsyncConnection) -> None:
        await register_vector_async(conn)

    pool = AsyncConnectionPool(settings.database_url, min_size=1, max_size=10, configure=configure, open=False)
    await pool.open(wait=True, timeout=30)
    return pool


async def reset_db(settings: Settings) -> None:
    """Drop all DocuMind tables (used when switching embedding models)."""
    async with await psycopg.AsyncConnection.connect(settings.database_url, autocommit=True) as conn:
        await conn.execute("DROP TABLE IF EXISTS chunks, documents, meta CASCADE")
    logger.info("database reset")
