"""Everything the HTTP handlers need, built once in the app lifespan and kept on app.state.rg."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from routeguard.api.throttle import RejectionLogThrottle
from routeguard.breaker import BreakerRegistry
from routeguard.clock import Clock
from routeguard.config import AppConfig, Settings
from routeguard.gateway import Gateway
from routeguard.ratelimit import RateLimiter
from routeguard.storage.log_store import LogStore


@dataclass
class AppState:
    settings: Settings
    config: AppConfig
    gateway: Gateway
    rate_limiter: RateLimiter
    breakers: BreakerRegistry
    log_store: LogStore
    clock: Clock
    # Caps rate_limited log rows to one per client per window.
    rejection_throttle: RejectionLogThrottle
    # Unique names of providers used by usable tiers, in config order.
    tier_providers: list[str]
    skipped_providers: list[str]
    # Run in reverse order on shutdown.
    closers: list[Callable[[], Awaitable[None]]] = field(default_factory=list)
