"""Local persistent SQLite cache for LLM responses, embeddings, and literature queries."""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from typing_extensions import Self

logger = logging.getLogger(__name__)

CacheTable = Literal["llm_cache", "embedding_cache", "literature_cache"]
VALID_TABLES: frozenset[str] = frozenset({"llm_cache", "embedding_cache", "literature_cache"})


class SQLiteCache:
    """Thread-safe local SQLite cache with WAL mode, TTL expiration, and graceful degradation."""

    def __init__(
        self,
        db_path: str | Path = ".ideakit_cache/ideakit_cache.sqlite3",
        *,
        default_ttl: float | None = None,
        enabled: bool = True,
    ) -> None:
        self.db_path = Path(db_path)
        self.default_ttl = default_ttl
        self.enabled = enabled
        self._lock = threading.RLock()
        self._conn: sqlite3.Connection | None = None
        self._degraded = False

        if self.enabled:
            self._init_db()

    @property
    def is_available(self) -> bool:
        """Return True if caching is enabled and the underlying SQLite connection is healthy."""
        return self.enabled and not self._degraded and self._conn is not None

    @staticmethod
    def make_key(params: Any) -> str:
        """Build a deterministic SHA-256 hex digest from normalized JSON-serializable parameters."""
        canonical = json.dumps(
            params,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
            default=str,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def _resolve_key(self, key: str | Any) -> str:
        return key if isinstance(key, str) else self.make_key(key)

    @staticmethod
    def _validate_table(table: str) -> str:
        if table not in VALID_TABLES:
            raise ValueError(f"Invalid cache table '{table}'. Expected one of {sorted(VALID_TABLES)}.")
        return table

    def _init_db(self) -> None:
        with self._lock:
            try:
                self.db_path.parent.mkdir(parents=True, exist_ok=True)
                conn = sqlite3.connect(
                    str(self.db_path),
                    timeout=5.0,
                    check_same_thread=False,
                )
                conn.execute("PRAGMA journal_mode=WAL;")
                conn.execute("PRAGMA synchronous=NORMAL;")
                conn.execute("PRAGMA busy_timeout=5000;")
                for table in VALID_TABLES:
                    conn.execute(
                        f"""
                        CREATE TABLE IF NOT EXISTS {table} (
                            cache_key TEXT PRIMARY KEY,
                            payload TEXT NOT NULL,
                            created_at REAL NOT NULL,
                            expires_at REAL
                        );
                        """
                    )
                    conn.execute(
                        f"CREATE INDEX IF NOT EXISTS idx_{table}_expires ON {table}(expires_at);"
                    )
                conn.commit()
                self._conn = conn
                self._degraded = False
            except (sqlite3.Error, OSError) as exc:
                logger.warning("SQLiteCache initialization failed (%s); degrading to no-op cache.", exc)
                self._degrade()

    def _degrade(self) -> None:
        self._degraded = True
        if self._conn is not None:
            try:
                self._conn.close()
            except sqlite3.Error:
                pass
            self._conn = None

    def get(self, table: CacheTable, key: str | Any) -> Any | None:
        """Retrieve a cached JSON-decoded value, returning None on miss, expiry, or error."""
        table_name = self._validate_table(table)
        if not self.is_available:
            return None
        cache_key = self._resolve_key(key)
        now = time.time()
        with self._lock:
            if self._conn is None:
                return None
            try:
                row = self._conn.execute(
                    f"SELECT payload, expires_at FROM {table_name} WHERE cache_key = ?;",
                    (cache_key,),
                ).fetchone()
                if row is None:
                    return None
                payload, expires_at = row
                if expires_at is not None and now >= float(expires_at):
                    self._conn.execute(
                        f"DELETE FROM {table_name} WHERE cache_key = ?;",
                        (cache_key,),
                    )
                    self._conn.commit()
                    return None
                try:
                    return json.loads(payload)
                except (json.JSONDecodeError, TypeError):
                    self._conn.execute(
                        f"DELETE FROM {table_name} WHERE cache_key = ?;",
                        (cache_key,),
                    )
                    self._conn.commit()
                    return None
            except sqlite3.Error as exc:
                logger.warning("SQLiteCache get failed (%s); degrading cache.", exc)
                self._degrade()
                return None

    def set(
        self,
        table: CacheTable,
        key: str | Any,
        value: Any,
        *,
        ttl: float | None = None,
    ) -> bool:
        """Store a JSON-serializable value in the cache. Returns False if degraded or unserializable."""
        table_name = self._validate_table(table)
        if not self.is_available:
            return False
        cache_key = self._resolve_key(key)
        effective_ttl = ttl if ttl is not None else self.default_ttl
        now = time.time()
        expires_at = (now + effective_ttl) if effective_ttl is not None else None
        try:
            payload = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        except (TypeError, ValueError) as exc:
            logger.warning("SQLiteCache skipped unserializable value for %s: %s", table_name, exc)
            return False

        with self._lock:
            if self._conn is None:
                return False
            try:
                self._conn.execute(
                    f"""
                    INSERT OR REPLACE INTO {table_name} (cache_key, payload, created_at, expires_at)
                    VALUES (?, ?, ?, ?);
                    """,
                    (cache_key, payload, now, expires_at),
                )
                self._conn.commit()
                return True
            except sqlite3.Error as exc:
                logger.warning("SQLiteCache set failed (%s); degrading cache.", exc)
                self._degrade()
                return False

    def delete(self, table: CacheTable, key: str | Any) -> bool:
        """Delete a single entry from the given cache table."""
        table_name = self._validate_table(table)
        if not self.is_available:
            return False
        cache_key = self._resolve_key(key)
        with self._lock:
            if self._conn is None:
                return False
            try:
                cur = self._conn.execute(
                    f"DELETE FROM {table_name} WHERE cache_key = ?;",
                    (cache_key,),
                )
                self._conn.commit()
                return cur.rowcount > 0
            except sqlite3.Error as exc:
                logger.warning("SQLiteCache delete failed (%s); degrading cache.", exc)
                self._degrade()
                return False

    def clear(self, table: CacheTable | None = None) -> None:
        """Clear one table or all cache tables."""
        tables = [self._validate_table(table)] if table is not None else sorted(VALID_TABLES)
        if not self.is_available:
            return
        with self._lock:
            if self._conn is None:
                return
            try:
                for t in tables:
                    self._conn.execute(f"DELETE FROM {t};")
                self._conn.commit()
            except sqlite3.Error as exc:
                logger.warning("SQLiteCache clear failed (%s); degrading cache.", exc)
                self._degrade()

    def purge_expired(self, table: CacheTable | None = None) -> int:
        """Remove expired rows from one or all cache tables and return the deleted count."""
        tables = [self._validate_table(table)] if table is not None else sorted(VALID_TABLES)
        if not self.is_available:
            return 0
        now = time.time()
        removed = 0
        with self._lock:
            if self._conn is None:
                return 0
            try:
                for t in tables:
                    cur = self._conn.execute(
                        f"DELETE FROM {t} WHERE expires_at IS NOT NULL AND expires_at <= ?;",
                        (now,),
                    )
                    removed += cur.rowcount
                self._conn.commit()
                return removed
            except sqlite3.Error as exc:
                logger.warning("SQLiteCache purge_expired failed (%s); degrading cache.", exc)
                self._degrade()
                return 0

    def stats(self) -> dict[str, int]:
        """Return entry counts per cache table."""
        counts: dict[str, int] = {t: 0 for t in sorted(VALID_TABLES)}
        if not self.is_available:
            return counts
        with self._lock:
            if self._conn is None:
                return counts
            try:
                for t in counts:
                    row = self._conn.execute(f"SELECT COUNT(*) FROM {t};").fetchone()
                    counts[t] = int(row[0]) if row else 0
                return counts
            except sqlite3.Error as exc:
                logger.warning("SQLiteCache stats failed (%s); degrading cache.", exc)
                self._degrade()
                return {t: 0 for t in sorted(VALID_TABLES)}

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                except sqlite3.Error:
                    pass
                self._conn = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
