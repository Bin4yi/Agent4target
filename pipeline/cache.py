"""Redis-backed API response cache with TTL."""
from __future__ import annotations

import json
from datetime import date
from typing import TYPE_CHECKING, Any

from config.settings import settings

if TYPE_CHECKING:
    import redis


class RedisCache:
    TTL_API = 60 * 60 * 24          # 24 hours for live API responses
    TTL_DEPMAP = 60 * 60 * 24 * 7   # 7 days for DepMap (rarely changes)

    def __init__(self):
        self._client: redis.Redis | None = None

    @property
    def client(self) -> redis.Redis:
        if self._client is None:
            import redis
            self._client = redis.from_url(settings.redis_url, decode_responses=True)
        return self._client

    def _key(self, ensembl_id: str, source: str, date_str: str | None = None) -> str:
        ds = date_str or str(date.today())
        return f"a4t:evidence:{ensembl_id}:{source}:{ds}"

    def get(self, ensembl_id: str, source: str) -> Any | None:
        try:
            raw = self.client.get(self._key(ensembl_id, source))
            if raw:
                return json.loads(raw)
        except Exception:
            pass
        return None

    def set(self, ensembl_id: str, source: str, data: Any) -> None:
        ttl = self.TTL_DEPMAP if source == "depmap" else self.TTL_API
        try:
            self.client.setex(
                self._key(ensembl_id, source),
                ttl,
                json.dumps(data, default=str),
            )
        except Exception:
            pass

    def invalidate(self, ensembl_id: str, source: str) -> None:
        try:
            self.client.delete(self._key(ensembl_id, source))
        except Exception:
            pass

    def ping(self) -> bool:
        try:
            return self.client.ping()
        except Exception:
            return False
