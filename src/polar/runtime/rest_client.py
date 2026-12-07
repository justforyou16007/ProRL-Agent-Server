"""Placeholder async RESTful client for remote sandbox container lifecycle.

Lifecycle protocol (asynchronous 3-step creation):
  1. ``create_container(...)``  -> returns ``container_id`` immediately.
  2. ``get_container_status(container_id)`` -> polled until status is running.
  3. ``get_container_ssh_info(container_id)`` -> returns ``SshEndpoint(host, port, user)``.
  4. ``stop_container(container_id)`` / ``delete_container(container_id)`` on teardown.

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

    # Polling & HTTP timeouts
    request_timeout_sec: float = 30.0
    poll_interval_sec: float = 2.0
    start_timeout_sec: float = 300.0
    verify_ssl: bool = True

    # Status normalization (case-insensitive)
    running_statuses: tuple[str, ...] = ("running", "ready", "started")
    failed_statuses: tuple[str, ...] = ("failed", "error", "exited", "stopped", "deleted")

    # Optional static extra body merged into create_container payload
    create_extra_payload: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> RestApiConfig:
        data = dict(raw or {})
        running = data.get("running_statuses")
        failed = data.get("failed_statuses")
        return cls(
            base_url=str(data.get("base_url") or cls.base_url).rstrip("/"),
            auth_token=(
                str(data["auth_token"]).strip()
                if data.get("auth_token") not in (None, "")
                else None
            ),
            auth_header=str(data.get("auth_header") or cls.auth_header),
            auth_scheme=str(data.get("auth_scheme") if data.get("auth_scheme") is not None else cls.auth_scheme),
            extra_headers={str(k): str(v) for k, v in (data.get("extra_headers") or {}).items()},
            create_path=str(data.get("create_path") or cls.create_path),
            create_method=str(data.get("create_method") or cls.create_method).upper(),
            status_path=str(data.get("status_path") or cls.status_path),
            status_method=str(data.get("status_method") or cls.status_method).upper(),
            ssh_info_path=str(data.get("ssh_info_path") or cls.ssh_info_path),
            ssh_info_method=str(data.get("ssh_info_method") or cls.ssh_info_method).upper(),
            stop_path=str(data.get("stop_path") or cls.stop_path),
            stop_method=str(data.get("stop_method") or cls.stop_method).upper(),
            delete_path=str(data.get("delete_path") or cls.delete_path),
            delete_method=str(data.get("delete_method") or cls.delete_method).upper(),
            request_timeout_sec=float(data.get("request_timeout_sec", cls.request_timeout_sec)),
            poll_interval_sec=float(data.get("poll_interval_sec", cls.poll_interval_sec)),
            start_timeout_sec=float(data.get("start_timeout_sec", cls.start_timeout_sec)),
            verify_ssl=bool(data.get("verify_ssl", cls.verify_ssl)),
            running_statuses=(
                tuple(str(s).strip().lower() for s in running if str(s).strip())
                if running is not None
                else cls.running_statuses
            ),
            failed_statuses=(
                tuple(str(s).strip().lower() for s in failed if str(s).strip())
                if failed is not None
                else cls.failed_statuses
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
            data = body.get("data") if isinstance(body.get("data"), dict) else body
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
            data = body.get("data") if isinstance(body.get("data"), dict) else body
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
            data = body.get("data") if isinstance(body.get("data"), dict) else body
            ssh_block = data.get("ssh") if isinstance(data.get("ssh"), dict) else data
            host = ssh_block.get("host") or ssh_block.get("ip") or ssh_block.get("ssh_host")
            port = ssh_block.get("port") or ssh_block.get("ssh_port") or 22
            user = ssh_block.get("user") or ssh_block.get("username") or ssh_block.get("ssh_user") or default_user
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
            resp.raise_for_status()
            body = resp.json()
        return self._extract_status(body)

    async def wait_until_running(self, container_id: str) -> str:
        """Poll ``get_container_status`` until container reaches a running status."""
        deadline = time.monotonic() + self.config.start_timeout_sec
        last_status = "unknown"
        while True:
            status, detail = await self.get_container_status(container_id)
            last_status = status
            if status in self.config.running_statuses:
                logger.info(
                    "REST container running: container_id=%s status=%s",
                    container_id,
                    status,
                )
                return status
            if status in self.config.failed_statuses:
                raise RuntimeError(
                    f"REST container {container_id} entered failed status={status!r}"
                    + (f" ({detail})" if detail else "")
                )
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"Timed out waiting for container {container_id} to start "
                    f"(last_status={last_status!r}, timeout={self.config.start_timeout_sec}s)"
                )
            await asyncio.sleep(min(self.config.poll_interval_sec, remaining))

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

    async def stop_container(self, container_id: str) -> None:
        path = self.config.stop_path.format(container_id=container_id)
        async with self._client() as client:
            resp = await client.request(self.config.stop_method, path)
            if resp.status_code == 404:
                return
            resp.raise_for_status()
        logger.info("REST stop_container ok: container_id=%s", container_id)

    async def delete_container(self, container_id: str) -> None:
        path = self.config.delete_path.format(container_id=container_id)
        async with self._client() as client:
            resp = await client.request(self.config.delete_method, path)
            if resp.status_code == 404:
                return
            resp.raise_for_status()
        logger.info("REST delete_container ok: container_id=%s", container_id)
