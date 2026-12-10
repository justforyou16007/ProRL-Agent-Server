"""Placeholder async RESTful client for remote sandbox container lifecycle.

All lifecycle operations on the remote container platform are asynchronous and
may take 5–10 minutes to finish:

  Create flow:
    1. ``create_container(...)``            -> returns ``container_id`` immediately.
    2. ``wait_until_running(container_id)`` -> polls ``get_container_status`` until
       status enters ``running_statuses`` (with transient HTTP error tolerance).
    3. ``get_container_ssh_info(container_id)`` -> returns ``SshEndpoint(host, port, user)``.

  Teardown flow:
    4. ``stop_container(container_id)`` + ``wait_until_stopped(container_id)``
       -> polls until container reaches ``stopped_statuses`` / 404.
    5. ``delete_container(container_id)`` + ``wait_until_deleted(container_id)``
       -> polls until container returns 404 or enters ``deleted_statuses``.

All HTTP paths, headers, request payloads, and response field extractors are
isolated in one place with explicit ``TODO(rest-api-adapt)`` markers so the
client can be adapted to the target cluster's container management API without
touching the SSH runtime or Polar gateway logic.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import logging
import time
from typing import Any

import httpx

logger = logging.getLogger(__name__)


class ContainerNotFoundError(LookupError):
    """Raised when the container status endpoint returns HTTP 404."""


@dataclass(frozen=True, slots=True)
class SshEndpoint:
    """SSH connection endpoint returned for a running remote container."""

    host: str
    port: int = 22
    user: str = "root"


@dataclass(frozen=True, slots=True)
class RestApiConfig:
    """Configuration for the remote container management RESTful API.

    TODO(rest-api-adapt): Adjust default paths / status sets / auth header to
    match the production container platform on the target host.
    """

    base_url: str = "http://127.0.0.1:19000"  # PLACEHOLDER: replace on deployment host
    auth_token: str | None = None
    auth_header: str = "Authorization"
    auth_scheme: str = "Bearer"
    extra_headers: dict[str, str] = field(default_factory=dict)

    # Endpoint templates ({container_id} is interpolated)
    create_path: str = "/api/v1/containers"
    create_method: str = "POST"
    status_path: str = "/api/v1/containers/{container_id}/status"
    status_method: str = "GET"
    ssh_info_path: str = "/api/v1/containers/{container_id}/ssh"
    ssh_info_method: str = "GET"
    stop_path: str = "/api/v1/containers/{container_id}/stop"
    stop_method: str = "POST"
    delete_path: str = "/api/v1/containers/{container_id}"
    delete_method: str = "DELETE"

    # Polling & HTTP timeouts (defaults sized for 5-10 min async container ops)
    request_timeout_sec: float = 30.0
    poll_interval_sec: float = 5.0
    start_timeout_sec: float = 900.0
    stop_timeout_sec: float = 600.0
    delete_timeout_sec: float = 600.0
    wait_for_stop: bool = True
    wait_for_delete: bool = True
    # Recreate retry settings when creation/startup/SSH-init fails
    create_max_attempts: int = 3
    create_retry_backoff_sec: float = 10.0
    # Transient polling error budget (consecutive HTTP/network errors during status poll)
    max_consecutive_poll_errors: int = 5
    verify_ssl: bool = True

    # Status normalization (case-insensitive)
    running_statuses: tuple[str, ...] = ("running", "ready", "started")
    failed_statuses: tuple[str, ...] = ("failed", "error", "exited", "stopped", "deleted")
    stopped_statuses: tuple[str, ...] = ("stopped", "exited", "terminated", "deleted")
    stop_failed_statuses: tuple[str, ...] = ("failed", "error")
    deleted_statuses: tuple[str, ...] = ("deleted", "removed", "not_found")
    delete_failed_statuses: tuple[str, ...] = ("failed", "error")

    # Optional static extra body merged into create_container payload
    create_extra_payload: dict[str, Any] = field(default_factory=dict)

    @staticmethod
    def _parse_status_tuple(raw: Any, default: tuple[str, ...]) -> tuple[str, ...]:
        if raw is None:
            return default
        return tuple(str(s).strip().lower() for s in raw if str(s).strip())

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> RestApiConfig:
        data = dict(raw or {})
        defaults = cls()
        create_max_attempts = int(
            data.get("create_max_attempts", defaults.create_max_attempts)
        )
        if create_max_attempts < 1:
            raise ValueError("rest_api.create_max_attempts must be >= 1")
        max_poll_errors = int(
            data.get("max_consecutive_poll_errors", defaults.max_consecutive_poll_errors)
        )
        if max_poll_errors < 1:
            raise ValueError("rest_api.max_consecutive_poll_errors must be >= 1")
        return cls(
            base_url=str(data.get("base_url") or defaults.base_url).rstrip("/"),
            auth_token=(
                str(data["auth_token"]).strip()
                if data.get("auth_token") not in (None, "")
                else None
            ),
            auth_header=str(data.get("auth_header") or defaults.auth_header),
            auth_scheme=str(
                data.get("auth_scheme")
                if data.get("auth_scheme") is not None
                else defaults.auth_scheme
            ),
            extra_headers={str(k): str(v) for k, v in (data.get("extra_headers") or {}).items()},
            create_path=str(data.get("create_path") or defaults.create_path),
            create_method=str(data.get("create_method") or defaults.create_method).upper(),
            status_path=str(data.get("status_path") or defaults.status_path),
            status_method=str(data.get("status_method") or defaults.status_method).upper(),
            ssh_info_path=str(data.get("ssh_info_path") or defaults.ssh_info_path),
            ssh_info_method=str(data.get("ssh_info_method") or defaults.ssh_info_method).upper(),
            stop_path=str(data.get("stop_path") or defaults.stop_path),
            stop_method=str(data.get("stop_method") or defaults.stop_method).upper(),
            delete_path=str(data.get("delete_path") or defaults.delete_path),
            delete_method=str(data.get("delete_method") or defaults.delete_method).upper(),
            request_timeout_sec=float(
                data.get("request_timeout_sec", defaults.request_timeout_sec)
            ),
            poll_interval_sec=float(data.get("poll_interval_sec", defaults.poll_interval_sec)),
            start_timeout_sec=float(data.get("start_timeout_sec", defaults.start_timeout_sec)),
            stop_timeout_sec=float(data.get("stop_timeout_sec", defaults.stop_timeout_sec)),
            delete_timeout_sec=float(data.get("delete_timeout_sec", defaults.delete_timeout_sec)),
            wait_for_stop=bool(data.get("wait_for_stop", defaults.wait_for_stop)),
            wait_for_delete=bool(data.get("wait_for_delete", defaults.wait_for_delete)),
            create_max_attempts=create_max_attempts,
            create_retry_backoff_sec=float(
                data.get("create_retry_backoff_sec", defaults.create_retry_backoff_sec)
            ),
            max_consecutive_poll_errors=max_poll_errors,
            verify_ssl=bool(data.get("verify_ssl", defaults.verify_ssl)),
            running_statuses=cls._parse_status_tuple(
                data.get("running_statuses"), defaults.running_statuses
            ),
            failed_statuses=cls._parse_status_tuple(
                data.get("failed_statuses"), defaults.failed_statuses
            ),
            stopped_statuses=cls._parse_status_tuple(
                data.get("stopped_statuses"), defaults.stopped_statuses
            ),
            stop_failed_statuses=cls._parse_status_tuple(
                data.get("stop_failed_statuses"), defaults.stop_failed_statuses
            ),
            deleted_statuses=cls._parse_status_tuple(
                data.get("deleted_statuses"), defaults.deleted_statuses
            ),
            delete_failed_statuses=cls._parse_status_tuple(
                data.get("delete_failed_statuses"), defaults.delete_failed_statuses
            ),
            create_extra_payload=dict(data.get("create_extra_payload") or {}),
        )


class RestContainerLifecycleClient:
    """Async RESTful API client for creating, polling, inspecting, stopping, and deleting containers."""

    def __init__(
        self,
        config: RestApiConfig,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.config = config
        self._transport = transport

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", **self.config.extra_headers}
        if self.config.auth_token:
            value = (
                f"{self.config.auth_scheme} {self.config.auth_token}"
                if self.config.auth_scheme
                else self.config.auth_token
            )
            headers[self.config.auth_header] = value
        return headers

    def _client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url=self.config.base_url,
            headers=self._headers(),
            timeout=self.config.request_timeout_sec,
            verify=self.config.verify_ssl,
            trust_env=False,
            transport=self._transport,
        )

    def _build_create_payload(
        self,
        *,
        name: str,
        image: str,
        env: dict[str, str],
        cpus: int | None,
        memory_mb: int | None,
        gpus: int,
        workdir: str | None,
        ssh_public_key: str | None,
        metadata: dict[str, Any],
    ) -> dict[str, Any]:
        """Build the placeholder JSON body for container creation.

        TODO(rest-api-adapt): Map these fields to the target platform's request schema.
        """
        effective_env = dict(env)
        if ssh_public_key:
            effective_env.setdefault("SSH_AUTHORIZED_KEYS", ssh_public_key)
        payload: dict[str, Any] = {
            "name": name,
            "image": image,
            "env": effective_env,
            "metadata": dict(metadata),
        }
        if cpus is not None:
            payload["cpus"] = cpus
        if memory_mb is not None:
            payload["memory_mb"] = memory_mb
        if gpus > 0:
            payload["gpus"] = gpus
        if workdir:
            payload["workdir"] = workdir
        if ssh_public_key:
            payload["ssh_public_key"] = ssh_public_key
        if self.config.create_extra_payload:
            payload.update(self.config.create_extra_payload)
        return payload

    @staticmethod
    def _extract_container_id(body: Any) -> str:
        """Extract ``container_id`` from create response.

        TODO(rest-api-adapt): Adjust key path if your platform nests it differently.
        """
        if isinstance(body, dict):
            raw_data = body.get("data")
            data: dict[str, Any] = raw_data if isinstance(raw_data, dict) else body
            for key in ("container_id", "id", "instance_id"):
                value = data.get(key)
                if value is not None and str(value).strip():
                    return str(value).strip()
        raise RuntimeError(f"REST create_container response missing container_id: {body!r}")

    @staticmethod
    def _extract_status(body: Any) -> tuple[str, str | None]:
        """Extract ``(status, detail)`` from status response.

        TODO(rest-api-adapt): Adjust key path if your platform nests it differently.
        """
        if isinstance(body, dict):
            raw_data = body.get("data")
            data: dict[str, Any] = raw_data if isinstance(raw_data, dict) else body
            for key in ("status", "state", "phase"):
                value = data.get(key)
                if value is not None and str(value).strip():
                    detail = data.get("message") or data.get("reason") or data.get("error")
                    return str(value).strip().lower(), (str(detail) if detail else None)
        raise RuntimeError(f"REST get_container_status response missing status: {body!r}")

    @staticmethod
    def _extract_ssh_info(body: Any, *, default_user: str) -> SshEndpoint:
        """Extract ``SshEndpoint`` from SSH info response.

        TODO(rest-api-adapt): Adjust key path if your platform nests it differently.
        """
        if isinstance(body, dict):
            raw_data = body.get("data")
            data: dict[str, Any] = raw_data if isinstance(raw_data, dict) else body
            raw_ssh = data.get("ssh")
            ssh_block: dict[str, Any] = raw_ssh if isinstance(raw_ssh, dict) else data
            host = ssh_block.get("host") or ssh_block.get("ip") or ssh_block.get("ssh_host")
            port = ssh_block.get("port") or ssh_block.get("ssh_port") or 22
            user = (
                ssh_block.get("user")
                or ssh_block.get("username")
                or ssh_block.get("ssh_user")
                or default_user
            )
            if host is not None and str(host).strip():
                return SshEndpoint(
                    host=str(host).strip(),
                    port=int(port),
                    user=str(user).strip() or default_user,
                )
        raise RuntimeError(f"REST get_container_ssh_info response missing host: {body!r}")

    async def create_container(
        self,
        *,
        name: str,
        image: str,
        env: dict[str, str] | None = None,
        cpus: int | None = None,
        memory_mb: int | None = None,
        gpus: int = 0,
        workdir: str | None = None,
        ssh_public_key: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        payload = self._build_create_payload(
            name=name,
            image=image,
            env=env or {},
            cpus=cpus,
            memory_mb=memory_mb,
            gpus=gpus,
            workdir=workdir,
            ssh_public_key=ssh_public_key,
            metadata=metadata or {},
        )
        async with self._client() as client:
            resp = await client.request(
                self.config.create_method,
                self.config.create_path,
                json=payload,
            )
            resp.raise_for_status()
            body = resp.json()
        container_id = self._extract_container_id(body)
        logger.info("REST create_container ok: name=%s container_id=%s", name, container_id)
        return container_id

    async def get_container_status(self, container_id: str) -> tuple[str, str | None]:
        path = self.config.status_path.format(container_id=container_id)
        async with self._client() as client:
            resp = await client.request(self.config.status_method, path)
            if resp.status_code == 404:
                raise ContainerNotFoundError(f"container {container_id} not found (404)")
            resp.raise_for_status()
            body = resp.json()
        return self._extract_status(body)

    async def _poll_status(
        self,
        container_id: str,
        *,
        operation: str,
        timeout_sec: float,
        target_statuses: tuple[str, ...],
        failed_statuses: tuple[str, ...],
        not_found_is_target: bool = False,
    ) -> str:
        """Poll ``get_container_status`` until reaching target/failed state or timeout."""
        deadline = time.monotonic() + timeout_sec
        last_status = "unknown"
        consecutive_errors = 0
        while True:
            try:
                status, detail = await self.get_container_status(container_id)
                consecutive_errors = 0
            except ContainerNotFoundError:
                if not_found_is_target:
                    logger.info(
                        "REST %s complete (404): container_id=%s",
                        operation,
                        container_id,
                    )
                    return "deleted"
                raise RuntimeError(
                    f"REST container {container_id} disappeared (404) while waiting for {operation}"
                )
            except Exception as exc:
                consecutive_errors += 1
                remaining = deadline - time.monotonic()
                if (
                    consecutive_errors >= self.config.max_consecutive_poll_errors
                    or remaining <= 0
                ):
                    raise RuntimeError(
                        f"REST status poll failed {consecutive_errors} times while waiting for "
                        f"{operation} on container {container_id}: {exc}"
                    ) from exc
                logger.warning(
                    "Transient REST status poll error (%d/%d) during %s for %s: %s",
                    consecutive_errors,
                    self.config.max_consecutive_poll_errors,
                    operation,
                    container_id,
                    exc,
                )
                await asyncio.sleep(min(self.config.poll_interval_sec, remaining))
                continue

            last_status = status
            if status in target_statuses:
                logger.info(
                    "REST %s reached target status=%s: container_id=%s",
                    operation,
                    status,
                    container_id,
                )
                return status
            if status in failed_statuses:
                raise RuntimeError(
                    f"REST container {container_id} entered failed status={status!r} "
                    f"during {operation}" + (f" ({detail})" if detail else "")
                )

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"Timed out waiting for {operation} on container {container_id} "
                    f"(last_status={last_status!r}, timeout={timeout_sec}s)"
                )
            await asyncio.sleep(min(self.config.poll_interval_sec, remaining))

    async def wait_until_running(self, container_id: str) -> str:
        """Poll ``get_container_status`` until container reaches a running status."""
        return await self._poll_status(
            container_id,
            operation="start",
            timeout_sec=self.config.start_timeout_sec,
            target_statuses=self.config.running_statuses,
            failed_statuses=self.config.failed_statuses,
            not_found_is_target=False,
        )

    async def wait_until_stopped(self, container_id: str) -> str:
        """Poll ``get_container_status`` until container reaches a stopped status or 404."""
        return await self._poll_status(
            container_id,
            operation="stop",
            timeout_sec=self.config.stop_timeout_sec,
            target_statuses=self.config.stopped_statuses,
            failed_statuses=self.config.stop_failed_statuses,
            not_found_is_target=True,
        )

    async def wait_until_deleted(self, container_id: str) -> str:
        """Poll ``get_container_status`` until container returns 404 or deleted status."""
        return await self._poll_status(
            container_id,
            operation="delete",
            timeout_sec=self.config.delete_timeout_sec,
            target_statuses=self.config.deleted_statuses,
            failed_statuses=self.config.delete_failed_statuses,
            not_found_is_target=True,
        )

    async def get_container_ssh_info(
        self,
        container_id: str,
        *,
        default_user: str = "root",
    ) -> SshEndpoint:
        path = self.config.ssh_info_path.format(container_id=container_id)
        async with self._client() as client:
            resp = await client.request(self.config.ssh_info_method, path)
            resp.raise_for_status()
            body = resp.json()
        endpoint = self._extract_ssh_info(body, default_user=default_user)
        logger.info(
            "REST get_container_ssh_info ok: container_id=%s endpoint=%s@%s:%d",
            container_id,
            endpoint.user,
            endpoint.host,
            endpoint.port,
        )
        return endpoint

    async def stop_container(
        self,
        container_id: str,
        *,
        wait: bool | None = None,
    ) -> None:
        """Submit async stop request and optionally poll until container is stopped."""
        path = self.config.stop_path.format(container_id=container_id)
        async with self._client() as client:
            resp = await client.request(self.config.stop_method, path)
            if resp.status_code == 404:
                logger.info("REST stop_container skipped (404): container_id=%s", container_id)
                return
            resp.raise_for_status()
        logger.info("REST stop_container submitted: container_id=%s", container_id)
        should_wait = self.config.wait_for_stop if wait is None else wait
        if should_wait:
            await self.wait_until_stopped(container_id)

    async def delete_container(
        self,
        container_id: str,
        *,
        wait: bool | None = None,
    ) -> None:
        """Submit async delete request and optionally poll until container is deleted."""
        path = self.config.delete_path.format(container_id=container_id)
        async with self._client() as client:
            resp = await client.request(self.config.delete_method, path)
            if resp.status_code == 404:
                logger.info("REST delete_container skipped (404): container_id=%s", container_id)
                return
            resp.raise_for_status()
        logger.info("REST delete_container submitted: container_id=%s", container_id)
        should_wait = self.config.wait_for_delete if wait is None else wait
        if should_wait:
            await self.wait_until_deleted(container_id)
