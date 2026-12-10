"""Reusable pool of remote SSH containers for ``fast_init`` mode.

When ``fast_init`` is enabled on ``RemoteSshRuntime``:
- Containers are NOT stopped/deleted at the end of each rollout session.
- Instead, containers are managed in a shared ``RemoteSshContainerPool`` (either
  pre-provisioned via static SSH entries, dynamically created via the RESTful
  lifecycle API up to ``pool_size``, or pre-warmed via REST API).
- Each container is leased exclusively to ONE rollout/eval runtime at a time so
  two tasks never share the same container simultaneously. When all ``N``
  containers are busy, callers wait in a FIFO queue up to
  ``acquire_timeout_sec`` (default: 7200s / 2 hours).
- Right after a container enters the pool in a clean state, the pool scans and
  records its baseline PID whitelist (e.g., PID 1, sshd, platform daemons).
- On reuse / release, the pool kills every process NOT in the baseline PID
  whitelist (excluding the cleanup SSH session's own process tree) and clears
  only the configured workspace directory (plus ``/polar/session``).
- If a pooled container becomes unhealthy (SSH unreachable, dead per REST, or
  reset fails), the pool tears it down via the REST API (stop + delete) and
  recreates a fresh replacement container via REST API.

This module has zero dependency on Polar's rollout/gateway business logic and
can be imported directly by any repository that ``pip install``s ``polar``.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
import logging
import time
from typing import Any

from polar.runtime.rest_client import SshEndpoint

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class StaticContainerEntry:
    """One pre-existing SSH-accessible container configured in a static pool."""

    container_id: str
    host: str
    port: int = 22
    user: str = "root"
    pem_path: str | None = None

    @classmethod
    def from_dict(cls, raw: dict[str, Any], *, index: int) -> StaticContainerEntry:
        data = dict(raw or {})
        host = str(data.get("host") or data.get("ip") or data.get("ssh_host") or "").strip()
        if not host:
            raise ValueError(f"pool.containers[{index}] requires a non-empty host")
        port = int(data.get("port") or data.get("ssh_port") or 22)
        user = str(data.get("user") or data.get("ssh_user") or "root").strip() or "root"
        pem_raw = data.get("pem_path")
        cid = str(
            data.get("container_id")
            or data.get("id")
            or data.get("name")
            or f"static-{index}-{host}-{port}"
        ).strip()
        return cls(
            container_id=cid,
            host=host,
            port=port,
            user=user,
            pem_path=str(pem_raw).strip() if pem_raw else None,
        )


@dataclass(frozen=True, slots=True)
class FastInitPoolConfig:
    """Configuration for ``fast_init`` container reuse pooling."""

    enabled: bool = False
    pool_name: str = "default"
    # Total capacity N. When static `containers` are provided and pool_size is
    # unset (None), capacity defaults to len(containers); otherwise defaults to 1.
    pool_size: int | None = None
    # Wait queue timeout when all N containers are leased (default: 2 hours).
    acquire_timeout_sec: float = 7200.0
    # Optional pre-created containers (different host/port/pem_path supported).
    containers: tuple[StaticContainerEntry, ...] = ()
    # When True, destroy & recreate broken/unhealthy containers via REST API.
    recreate_unhealthy_via_rest: bool = True
    # Reset workspace on acquire (before task) and/or release (after task).
    reset_on_acquire: bool = True
    reset_on_release: bool = True
    # Extra directories to clear in addition to runtime workdir and /polar/session.
    extra_clean_dirs: tuple[str, ...] = ()

    @property
    def effective_pool_size(self) -> int:
        if self.pool_size is not None:
            return self.pool_size
        if self.containers:
            return len(self.containers)
        return 1

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> FastInitPoolConfig:
        data = dict(raw or {})
        defaults = cls()
        enabled = bool(data.get("enabled", defaults.enabled))
        pool_name = str(data.get("pool_name") or defaults.pool_name).strip() or defaults.pool_name
        raw_containers = data.get("containers") or ()
        entries = tuple(
            StaticContainerEntry.from_dict(item, index=idx)
            for idx, item in enumerate(raw_containers)
        )
        raw_pool_size = data.get("pool_size")
        pool_size = int(raw_pool_size) if raw_pool_size is not None else None
        if pool_size is not None and pool_size < 1:
            raise ValueError("fast_init.pool_size must be >= 1")
        if pool_size is not None and entries and pool_size < len(entries):
            raise ValueError(
                f"fast_init.pool_size ({pool_size}) cannot be smaller than "
                f"len(fast_init.containers) ({len(entries)})"
            )
        acquire_timeout_sec = float(
            data.get("acquire_timeout_sec", defaults.acquire_timeout_sec)
        )
        if acquire_timeout_sec <= 0:
            raise ValueError("fast_init.acquire_timeout_sec must be > 0")
        extra_clean = tuple(
            str(d).strip()
            for d in (data.get("extra_clean_dirs") or ())
            if str(d).strip()
        )
        return cls(
            enabled=enabled,
            pool_name=pool_name,
            pool_size=pool_size,
            acquire_timeout_sec=acquire_timeout_sec,
            containers=entries,
            recreate_unhealthy_via_rest=bool(
                data.get(
                    "recreate_unhealthy_via_rest",
                    defaults.recreate_unhealthy_via_rest,
                )
            ),
            reset_on_acquire=bool(
                data.get("reset_on_acquire", defaults.reset_on_acquire)
            ),
            reset_on_release=bool(
                data.get("reset_on_release", defaults.reset_on_release)
            ),
            extra_clean_dirs=extra_clean,
        )


@dataclass
class PooledContainerSlot:
    """Mutable state of one container slot inside ``RemoteSshContainerPool``."""

    slot_id: str
    container_id: str | None = None
    endpoint: SshEndpoint | None = None
    pem_path: str | None = None
    baseline_pids: frozenset[int] = field(default_factory=frozenset)
    managed_by_rest: bool = True
    initialized: bool = False
    synced_dirs_done: bool = False
    lease_owner: str | None = None
    reuse_count: int = 0


ProvisionSlotFn = Callable[[PooledContainerSlot], Awaitable[None]]
ResetSlotFn = Callable[[PooledContainerSlot], Awaitable[None]]
DestroySlotFn = Callable[[PooledContainerSlot], Awaitable[None]]


class RemoteSshContainerPool:
    """Exclusive-lease, FIFO-queued pool of remote SSH containers.

    Invariants:
    - At most ``capacity`` slots exist.
    - A slot is either idle in ``_idle_slots`` or exclusively leased by one
      session (``slot.lease_owner is not None``); two tasks can never occupy
      the same slot concurrently.
    - When all slots are leased, ``acquire()`` blocks in a FIFO queue until a
      slot is released or ``acquire_timeout_sec`` expires.
    - If a slot fails health/reset on acquire or release, the pool destroys
      the broken container via REST API and provisions a brand-new replacement
      container via REST API.
    """

    def __init__(self, config: FastInitPoolConfig) -> None:
        self.config = config
        self.capacity = config.effective_pool_size
        self._lock = asyncio.Lock()
        self._all_slots: list[PooledContainerSlot] = []
        self._idle_slots: list[PooledContainerSlot] = []
        self._waiters: list[asyncio.Future[PooledContainerSlot]] = []
        self._closed = False

        # Populate static slots first, then REST-provisioned slots up to capacity.
        for idx, entry in enumerate(config.containers):
            slot = PooledContainerSlot(
                slot_id=f"{config.pool_name}-slot-{idx}",
                container_id=entry.container_id,
                endpoint=SshEndpoint(
                    host=entry.host,
                    port=entry.port,
                    user=entry.user,
                ),
                pem_path=entry.pem_path,
                managed_by_rest=False,
                initialized=False,
            )
            self._all_slots.append(slot)
            self._idle_slots.append(slot)

        for idx in range(len(config.containers), self.capacity):
            slot = PooledContainerSlot(
                slot_id=f"{config.pool_name}-slot-{idx}",
                container_id=None,
                endpoint=None,
                pem_path=None,
                managed_by_rest=True,
                initialized=False,
            )
            self._all_slots.append(slot)
            self._idle_slots.append(slot)

    @property
    def idle_count(self) -> int:
        return len(self._idle_slots)

    @property
    def leased_count(self) -> int:
        return sum(1 for s in self._all_slots if s.lease_owner is not None)

    @property
    def waiter_count(self) -> int:
        return len(self._waiters)

    async def _checkout_slot(
        self,
        owner: str,
        *,
        timeout_sec: float | None = None,
    ) -> PooledContainerSlot:
        effective_timeout = (
            self.config.acquire_timeout_sec if timeout_sec is None else timeout_sec
        )
        loop = asyncio.get_running_loop()
        waiter: asyncio.Future[PooledContainerSlot] | None = None

        async with self._lock:
            if self._closed:
                raise RuntimeError(f"container pool {self.config.pool_name!r} is closed")
            if self._idle_slots:
                slot = self._idle_slots.pop(0)
                slot.lease_owner = owner
                return slot
            waiter = loop.create_future()
            self._waiters.append(waiter)
            logger.info(
                "Container pool %r busy (%d/%d leased); session %s queued (waiters=%d, timeout=%.0fs)",
                self.config.pool_name,
                self.leased_count,
                self.capacity,
                owner,
                len(self._waiters),
                effective_timeout,
            )

        try:
            slot = await asyncio.wait_for(waiter, timeout=effective_timeout)
        except asyncio.TimeoutError as exc:
            async with self._lock:
                if waiter in self._waiters:
                    self._waiters.remove(waiter)
            if waiter.done() and not waiter.cancelled():
                # Race: slot was handed off just as wait_for timed out; return it cleanly.
                await self._return_slot(waiter.result())
            raise TimeoutError(
                f"Timed out after {effective_timeout:.0f}s waiting for a free container "
                f"in pool {self.config.pool_name!r} (capacity={self.capacity})"
            ) from exc
        except asyncio.CancelledError:
            async with self._lock:
                if waiter in self._waiters:
                    self._waiters.remove(waiter)
            if waiter.done() and not waiter.cancelled():
                await self._return_slot(waiter.result())
            raise

        slot.lease_owner = owner
        return slot

    async def _return_slot(self, slot: PooledContainerSlot) -> None:
        async with self._lock:
            slot.lease_owner = None
            if self._closed:
                return
            while self._waiters:
                waiter = self._waiters.pop(0)
                if not waiter.done():
                    waiter.set_result(slot)
                    return
            self._idle_slots.append(slot)

    async def acquire(
        self,
        owner: str,
        *,
        provision_fn: ProvisionSlotFn,
        reset_fn: ResetSlotFn,
        destroy_fn: DestroySlotFn,
        timeout_sec: float | None = None,
    ) -> PooledContainerSlot:
        """Exclusively lease one ready, clean container slot.

        - If the slot has not been initialized yet (brand-new REST slot or
          first-time static SSH slot), ``provision_fn(slot)`` runs to ensure
          the container is running, SSH is ready, and ``baseline_pids`` is
          recorded.
        - If the slot was previously used and ``reset_on_acquire`` is enabled,
          ``reset_fn(slot)`` kills non-baseline processes and clears the
          workspace.
        - If provisioning or reset fails on an existing container and
          ``recreate_unhealthy_via_rest`` is enabled, the broken container is
          destroyed via ``destroy_fn(slot)`` and replaced with a fresh
          REST-created container via ``provision_fn(slot)``.
        """
        t0 = time.monotonic()
        slot = await self._checkout_slot(owner, timeout_sec=timeout_sec)
        wait_sec = time.monotonic() - t0
        if wait_sec >= 1.0:
            logger.info(
                "Session %s acquired pool slot %s after waiting %.1fs",
                owner,
                slot.slot_id,
                wait_sec,
            )

        try:
            if not slot.initialized:
                try:
                    await provision_fn(slot)
                except Exception as exc:
                    if not self.config.recreate_unhealthy_via_rest:
                        raise
                    logger.warning(
                        "Initial provision failed for slot %s (container_id=%s): %s; "
                        "destroying and recreating via REST API",
                        slot.slot_id,
                        slot.container_id,
                        exc,
                    )
                    await self._replace_broken_slot(
                        slot, destroy_fn=destroy_fn, provision_fn=provision_fn
                    )
                slot.initialized = True
            elif self.config.reset_on_acquire:
                try:
                    await reset_fn(slot)
                except Exception as exc:
                    if not self.config.recreate_unhealthy_via_rest:
                        raise
                    logger.warning(
                        "Slot %s (container_id=%s) failed health/reset on acquire: %s; "
                        "destroying and recreating via REST API",
                        slot.slot_id,
                        slot.container_id,
                        exc,
                    )
                    await self._replace_broken_slot(
                        slot, destroy_fn=destroy_fn, provision_fn=provision_fn
                    )
            slot.reuse_count += 1
            return slot
        except Exception:
            await self._return_slot(slot)
            raise

    async def release(
        self,
        slot: PooledContainerSlot,
        *,
        reset_fn: ResetSlotFn,
        destroy_fn: DestroySlotFn,
        provision_fn: ProvisionSlotFn | None = None,
        unhealthy: bool = False,
    ) -> None:
        """Reset and return a leased slot back to the pool (or rebuild if unhealthy)."""
        try:
            needs_rebuild = unhealthy
            if not needs_rebuild and self.config.reset_on_release and slot.initialized:
                try:
                    await reset_fn(slot)
                except Exception as exc:
                    logger.warning(
                        "Slot %s (container_id=%s) failed reset on release: %s",
                        slot.slot_id,
                        slot.container_id,
                        exc,
                    )
                    needs_rebuild = True

            if needs_rebuild:
                if self.config.recreate_unhealthy_via_rest:
                    logger.info(
                        "Rebuilding unhealthy slot %s (old container_id=%s) via REST API",
                        slot.slot_id,
                        slot.container_id,
                    )
                    await self._destroy_slot_safe(slot, destroy_fn=destroy_fn)
                    if provision_fn is not None and not self._closed:
                        try:
                            await provision_fn(slot)
                            slot.initialized = True
                        except Exception:
                            # Leave uninitialized so the next acquire() triggers a clean REST create.
                            logger.warning(
                                "Immediate replacement provision failed for slot %s; "
                                "will retry on next acquire()",
                                slot.slot_id,
                                exc_info=True,
                            )
                            slot.initialized = False
                else:
                    slot.initialized = False
        finally:
            await self._return_slot(slot)

    async def _destroy_slot_safe(
        self,
        slot: PooledContainerSlot,
        *,
        destroy_fn: DestroySlotFn,
    ) -> None:
        try:
            await destroy_fn(slot)
        except Exception:
            logger.warning(
                "Destroy failed while replacing unhealthy slot %s (container_id=%s)",
                slot.slot_id,
                slot.container_id,
                exc_info=True,
            )
        finally:
            slot.container_id = None
            slot.endpoint = None
            slot.pem_path = None
            slot.baseline_pids = frozenset()
            slot.managed_by_rest = True
            slot.initialized = False
            slot.synced_dirs_done = False

    async def _replace_broken_slot(
        self,
        slot: PooledContainerSlot,
        *,
        destroy_fn: DestroySlotFn,
        provision_fn: ProvisionSlotFn,
    ) -> None:
        await self._destroy_slot_safe(slot, destroy_fn=destroy_fn)
        await provision_fn(slot)
        slot.initialized = True

    async def shutdown(self, *, destroy_fn: DestroySlotFn | None = None) -> None:
        """Close the pool, cancel queued waiters, and optionally destroy REST-managed containers."""
        async with self._lock:
            self._closed = True
            waiters = list(self._waiters)
            self._waiters.clear()
            slots = list(self._all_slots)
            self._idle_slots.clear()

        for waiter in waiters:
            if not waiter.done():
                waiter.set_exception(
                    RuntimeError(f"container pool {self.config.pool_name!r} shut down")
                )

        if destroy_fn is not None:
            for slot in slots:
                if slot.container_id and slot.managed_by_rest:
                    await self._destroy_slot_safe(slot, destroy_fn=destroy_fn)


_POOL_REGISTRY: dict[tuple[int, str], RemoteSshContainerPool] = {}


def get_or_create_container_pool(config: FastInitPoolConfig) -> RemoteSshContainerPool:
    """Return the process-wide pool for the active event loop and ``config.pool_name``."""
    loop_id = id(asyncio.get_running_loop())
    key = (loop_id, config.pool_name)
    pool = _POOL_REGISTRY.get(key)
    if pool is None or pool._closed:
        pool = RemoteSshContainerPool(config)
        _POOL_REGISTRY[key] = pool
    return pool


def clear_container_pool_registry() -> None:
    """Clear the global pool registry (intended for tests and clean teardown)."""
    _POOL_REGISTRY.clear()
