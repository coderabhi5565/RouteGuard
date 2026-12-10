"""Log store interface and an in-memory implementation."""

from collections import deque
from itertools import islice
from typing import Protocol

from routeguard.storage.models import RequestLog


class LogStore(Protocol):
    async def write(self, record: RequestLog) -> None: ...

    async def recent(self, limit: int) -> list[RequestLog]:
        """Return up to `limit` records, newest first."""
        ...

    async def count(self) -> int:
        """Total number of requests ever logged."""
        ...

    async def close(self) -> None: ...


class MemoryLogStore:
    """Bounded in-memory store; oldest records are dropped first."""

    def __init__(self, max_records: int = 100_000) -> None:
        self._records: deque[RequestLog] = deque(maxlen=max_records)
        self._total = 0

    async def write(self, record: RequestLog) -> None:
        self._records.append(record)
        self._total += 1

    async def recent(self, limit: int) -> list[RequestLog]:
        if limit <= 0:
            return []
        return list(islice(reversed(self._records), limit))

    async def count(self) -> int:
        return self._total

    async def close(self) -> None:
        return None
