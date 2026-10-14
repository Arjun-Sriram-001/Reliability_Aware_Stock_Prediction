"""SQLite cache for web retrieval with TTL support."""
import sqlite3
import hashlib
import json
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional, Dict, Any
import threading


class WebCache:
    """Thread-safe SQLite cache with TTL."""

    def __init__(self, db_path: str = None):
        if db_path is None:
            db_path = str(Path(__file__).resolve().parent.parent.parent / "data" / "cache" / "web_retrieval.db")
        self.db_path = db_path
        self._lock = threading.Lock()
        self._init_db()

    def _init_db(self):
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            conn = sqlite3.connect(self.db_path)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS cache (
                    key TEXT PRIMARY KEY,
                    provider TEXT NOT NULL,
                    query_hash TEXT NOT NULL,
                    symbol TEXT,
                    response_json TEXT NOT NULL,
                    tier INTEGER NOT NULL,
                    retrieved_at TIMESTAMP NOT NULL,
                    expires_at TIMESTAMP NOT NULL
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_provider_query ON cache(provider, query_hash, symbol)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_expires ON cache(expires_at)")
            conn.commit()
            conn.close()

    def _make_key(self, provider: str, query: str, symbol: str = "") -> str:
        content = f"{provider}|{query}|{symbol}"
        return hashlib.sha256(content.encode()).hexdigest()[:32]

    def _make_query_hash(self, query: str) -> str:
        return hashlib.sha256(query.lower().strip().encode()).hexdigest()[:16]

    def get(self, provider: str, query: str, symbol: str = "") -> Optional[Dict[str, Any]]:
        key = self._make_key(provider, query, symbol)
        with self._lock:
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                "SELECT response_json, expires_at FROM cache WHERE key = ?",
                (key,)
            ).fetchone()
            conn.close()

        if row is None:
            return None

        expires_at = datetime.fromisoformat(row["expires_at"])
        if datetime.now() > expires_at:
            self.delete(provider, query, symbol)
            return None

        return json.loads(row["response_json"])

    def set(self, provider: str, query: str, symbol: str, data: Dict[str, Any], ttl_hours: float, tier: int = 3):
        key = self._make_key(provider, query, symbol)
        query_hash = self._make_query_hash(query)
        retrieved_at = datetime.now()
        expires_at = retrieved_at + timedelta(hours=ttl_hours)

        with self._lock:
            conn = sqlite3.connect(self.db_path)
            conn.execute("""
                INSERT OR REPLACE INTO cache (key, provider, query_hash, symbol, response_json, tier, retrieved_at, expires_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (key, provider, query_hash, symbol, json.dumps(data), tier, retrieved_at.isoformat(), expires_at.isoformat()))
            conn.commit()
            conn.close()

    def delete(self, provider: str, query: str, symbol: str = ""):
        key = self._make_key(provider, query, symbol)
        with self._lock:
            conn = sqlite3.connect(self.db_path)
            conn.execute("DELETE FROM cache WHERE key = ?", (key,))
            conn.commit()
            conn.close()

    def evict_expired(self):
        with self._lock:
            conn = sqlite3.connect(self.db_path)
            conn.execute("DELETE FROM cache WHERE expires_at < ?", (datetime.now().isoformat(),))
            conn.commit()
            conn.close()

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            total = conn.execute("SELECT COUNT(*) as c FROM cache").fetchone()["c"]
            expired = conn.execute("SELECT COUNT(*) as c FROM cache WHERE expires_at < ?", (datetime.now().isoformat(),)).fetchone()["c"]
            by_provider = conn.execute("SELECT provider, COUNT(*) as c FROM cache GROUP BY provider").fetchall()
            conn.close()
        return {
            "total_entries": total,
            "expired_entries": expired,
            "by_provider": {row["provider"]: row["c"] for row in by_provider},
        }

    def clear(self):
        with self._lock:
            conn = sqlite3.connect(self.db_path)
            conn.execute("DELETE FROM cache")
            conn.commit()
            conn.close()


_global_cache = None


def get_cache() -> WebCache:
    global _global_cache
    if _global_cache is None:
        _global_cache = WebCache()
    return _global_cache