"""Local persistent SQLite cache for LLM responses, embeddings, and literature queries."""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypeVar

if TYPE_CHECKING:
    from typing_extensions import Self

logger = logging.getLogger(__name__)

T = TypeVar("T")
CacheTable = Literal["llm_cache", "embedding_cache", "literature_cache"]
VALID_TABLES: frozenset[str] = frozenset({"llm_cache", "embedding_cache", "literature_cache"})

_PATH_LOCKS_GUARD = threading.Lock()
_PATH_LOCKS: dict[Path, threading.RLock] = {}


def _get_path_lock(db_path: Path) -> threading.RLock:
    resolved = db_path.expanduser().resolve()
    with _PATH_LOCKS_GUARD:
        lock = _PATH_LOCKS.get(resolved)
        if lock is None:
            lock = threading.RLock()
            _PATH_LOCKS[resolved] = lock
        return lock


def _is_busy_sqlite_error(exc: sqlite3.Error) -> bool:
    msg = str(exc).lower()
    return "locked" in msg or "busy" in msg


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
        self._lock = _get_path_lock(self.db_path)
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
                    timeout=10.0,
                    check_same_thread=False,
                )
                conn.execute("PRAGMA journal_mode=WAL;")
                conn.execute("PRAGMA synchronous=NORMAL;")
                conn.execute("PRAGMA busy_timeout=10000;")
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

    def _run_sqlite_op(self, op_name: str, default: T, fn: Callable[[sqlite3.Connection], T]) -> T:
        if not self.is_available:
            return default
        with self._lock:
            for attempt in range(6):
                if self._conn is None:
                    return default
                try:
                    return fn(self._conn)
                except sqlite3.OperationalError as exc:
                    if _is_busy_sqlite_error(exc) and attempt < 5:
                        time.sleep(0.005 * (2**attempt))
                        continue
                    logger.warning("SQLiteCache %s failed (%s); degrading cache.", op_name, exc)
                    self._degrade()
                    return default
                except sqlite3.Error as exc:
                    logger.warning("SQLiteCache %s failed (%s); degrading cache.", op_name, exc)
                    self._degrade()
                    return default
            return default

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

        def _op(conn: sqlite3.Connection) -> Any | None:
            row = conn.execute(
                f"SELECT payload, expires_at FROM {table_name} WHERE cache_key = ?;",
                (cache_key,),
            ).fetchone()
            if row is None:
                return None
            payload, expires_at = row
            if expires_at is not None and now >= float(expires_at):
                conn.execute(
                    f"DELETE FROM {table_name} WHERE cache_key = ?;",
                    (cache_key,),
                )
                conn.commit()
                return None
            try:
                return json.loads(payload)
            except (json.JSONDecodeError, TypeError):
                conn.execute(
                    f"DELETE FROM {table_name} WHERE cache_key = ?;",
                    (cache_key,),
                )
                conn.commit()
                return None

        return self._run_sqlite_op("get", None, _op)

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

        def _op(conn: sqlite3.Connection) -> bool:
            conn.execute(
                f"""
                INSERT OR REPLACE INTO {table_name} (cache_key, payload, created_at, expires_at)
                VALUES (?, ?, ?, ?);
                """,
                (cache_key, payload, now, expires_at),
            )
            conn.commit()
            return True

        return self._run_sqlite_op("set", False, _op)

    def delete(self, table: CacheTable, key: str | Any) -> bool:
        """Delete a single entry from the given cache table."""
        table_name = self._validate_table(table)
        if not self.is_available:
            return False
        cache_key = self._resolve_key(key)

        def _op(conn: sqlite3.Connection) -> bool:
            cur = conn.execute(
                f"DELETE FROM {table_name} WHERE cache_key = ?;",
                (cache_key,),
            )
            conn.commit()
            return cur.rowcount > 0

        return self._run_sqlite_op("delete", False, _op)

    def clear(self, table: CacheTable | None = None) -> None:
        """Clear one table or all cache tables."""
        tables = [self._validate_table(table)] if table is not None else sorted(VALID_TABLES)
        if not self.is_available:
            return

        def _op(conn: sqlite3.Connection) -> None:
            for t in tables:
                conn.execute(f"DELETE FROM {t};")
            conn.commit()

        self._run_sqlite_op("clear", None, _op)

    def purge_expired(self, table: CacheTable | None = None) -> int:
        """Remove expired rows from one or all cache tables and return the deleted count."""
        tables = [self._validate_table(table)] if table is not None else sorted(VALID_TABLES)
        if not self.is_available:
            return 0
        now = time.time()

        def _op(conn: sqlite3.Connection) -> int:
            removed = 0
            for t in tables:
                cur = conn.execute(
                    f"DELETE FROM {t} WHERE expires_at IS NOT NULL AND expires_at <= ?;",
                    (now,),
                )
                removed += cur.rowcount
            conn.commit()
            return removed

        return self._run_sqlite_op("purge_expired", 0, _op)

    def stats(self) -> dict[str, int]:
        """Return entry counts per cache table."""
        counts: dict[str, int] = {t: 0 for t in sorted(VALID_TABLES)}
        if not self.is_available:
            return counts

        def _op(conn: sqlite3.Connection) -> dict[str, int]:
            out = dict(counts)
            for t in out:
                row = conn.execute(f"SELECT COUNT(*) FROM {t};").fetchone()
                out[t] = int(row[0]) if row else 0
            return out

        return self._run_sqlite_op("stats", counts, _op)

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
