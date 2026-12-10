"""Remote container runtime backed by RESTful lifecycle API + SSH (PEM) + reverse tunnel.

Topology:
    Trainer / vLLM  <--- direct HTTP --->  Polar Host (non-training host)
                                                 |
                       REST API (create -> poll -> ssh_info -> stop -> delete)
                       SSH + PEM (exec, tar file sync, -R reverse tunnel)
                                                 v
                                       Remote Sandbox Container

Key behaviors:
- Container lifecycle does NOT touch local Docker daemon. It calls the async
  RESTful API client: ``create_container`` -> ``wait_until_running`` ->
  ``get_container_ssh_info`` on start (with cleanup + recreate retry on
  failure), and ``stop_container`` -> ``delete_container`` (with async status
  polling) on stop.
- Model traffic from inside the sandbox container flows over an SSH reverse
  port-forward (``ssh -N -R 127.0.0.1:<tunnel_port>:<gateway_host>:<gateway_port>``)
  back to the Polar gateway, which then forwards directly to the training-side
  vLLM proxy. A background watchdog automatically re-establishes the tunnel if
  SSH drops.
- Long-running ``exec()`` calls are detached inside the container (``nohup
  setsid``) and tracked via job files under ``/polar/session/.exec_jobs/``. If
  the SSH connection drops mid-rollout (exit code 255), the in-container agent
  keeps running while Polar reconnects (refreshing SSH info / verifying
  container liveness via REST) and re-attaches to collect the real exit code
  and stdout/stderr.
- File transfers (``upload_*`` / ``download_*``) automatically recover and
  retry on SSH transport disconnects (exit code 255).
"""

from __future__ import annotations

import asyncio
from contextlib import suppress
from dataclasses import dataclass
import io
import logging
import os
from pathlib import Path
import shlex
import tarfile
import time as _time_module
from typing import Any
from urllib.parse import urlparse
import uuid

from polar.runtime.base import (
    BaseRuntime,
    RUNTIME_AGENT_LOG_DIR,
    RUNTIME_ARTIFACTS_DIR,
    RUNTIME_EVAL_ARTIFACT_DIR,
    RUNTIME_EVAL_LOG_DIR,
    RUNTIME_LOGS_DIR,
    RUNTIME_SESSION_DIR,
)
from polar.runtime.models import ExecResult, RuntimeSpec
from polar.runtime.rest_client import (
    ContainerNotFoundError,
    RestApiConfig,
    RestContainerLifecycleClient,
    SshEndpoint,
)

logger = logging.getLogger(__name__)

_SSH_TRANSPORT_ERROR_RC = 255
_REMOTE_EXEC_JOBS_DIR = f"{RUNTIME_SESSION_DIR}/.exec_jobs"


@dataclass(frozen=True, slots=True)
class SshRuntimeConfig:
    """SSH + PEM authentication, disconnect recovery, and reverse tunnel configuration."""

    pem_path: str
    user: str = "root"
    public_key_path: str | None = None
    strict_host_key_checking: str = "no"
    connect_timeout_sec: int = 15
    ssh_ready_timeout_sec: float = 120.0
    ssh_ready_interval_sec: float = 2.0
    server_alive_interval_sec: int = 15
    server_alive_count_max: int = 3
    # Disconnect recovery
    ssh_retry_attempts: int = 5
    ssh_retry_backoff_sec: float = 2.0
    tunnel_reconnect_interval_sec: float = 2.0
    tunnel_reconnect_max_backoff_sec: float = 15.0
    exec_detached: bool = True
    # Reverse tunnel: container 127.0.0.1:<tunnel_remote_port> -> Polar gateway
    reverse_tunnel_enabled: bool = True
    tunnel_remote_port: int = 18100
    gateway_target_host: str = "127.0.0.1"
    gateway_target_port: int = 8200
    extra_ssh_options: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> SshRuntimeConfig:
        data = dict(raw or {})
        pem_path = str(data.get("pem_path") or "").strip()
        if not pem_path:
            raise ValueError("remote_ssh runtime requires kwargs.ssh.pem_path")
        defaults = cls(pem_path=pem_path)
        pub_raw = data.get("public_key_path")
        extra = data.get("extra_ssh_options") or ()
        ssh_retry_attempts = int(
            data.get("ssh_retry_attempts", defaults.ssh_retry_attempts)
        )
        if ssh_retry_attempts < 1:
            raise ValueError("ssh.ssh_retry_attempts must be >= 1")
        return cls(
            pem_path=pem_path,
            user=str(data.get("user") or defaults.user).strip() or defaults.user,
            public_key_path=str(pub_raw).strip() if pub_raw else None,
            strict_host_key_checking=str(
                data.get("strict_host_key_checking") or defaults.strict_host_key_checking
            ),
            connect_timeout_sec=int(
                data.get("connect_timeout_sec", defaults.connect_timeout_sec)
            ),
            ssh_ready_timeout_sec=float(
                data.get("ssh_ready_timeout_sec", defaults.ssh_ready_timeout_sec)
            ),
            ssh_ready_interval_sec=float(
                data.get("ssh_ready_interval_sec", defaults.ssh_ready_interval_sec)
            ),
            server_alive_interval_sec=int(
                data.get("server_alive_interval_sec", defaults.server_alive_interval_sec)
            ),
            server_alive_count_max=int(
                data.get("server_alive_count_max", defaults.server_alive_count_max)
            ),
            ssh_retry_attempts=ssh_retry_attempts,
            ssh_retry_backoff_sec=float(
                data.get("ssh_retry_backoff_sec", defaults.ssh_retry_backoff_sec)
            ),
            tunnel_reconnect_interval_sec=float(
                data.get(
                    "tunnel_reconnect_interval_sec",
                    defaults.tunnel_reconnect_interval_sec,
                )
            ),
            tunnel_reconnect_max_backoff_sec=float(
                data.get(
                    "tunnel_reconnect_max_backoff_sec",
                    defaults.tunnel_reconnect_max_backoff_sec,
                )
            ),
            exec_detached=bool(data.get("exec_detached", defaults.exec_detached)),
            reverse_tunnel_enabled=bool(
                data.get("reverse_tunnel_enabled", defaults.reverse_tunnel_enabled)
            ),
            tunnel_remote_port=int(
                data.get("tunnel_remote_port", defaults.tunnel_remote_port)
            ),
            gateway_target_host=str(
                data.get("gateway_target_host") or defaults.gateway_target_host
            ).strip()
            or defaults.gateway_target_host,
            gateway_target_port=int(
                data.get("gateway_target_port", defaults.gateway_target_port)
            ),
            extra_ssh_options=tuple(str(item) for item in extra if str(item).strip()),
        )


class RemoteSshRuntime(BaseRuntime):
    """Per-session container managed via RESTful API and driven over SSH + PEM."""

    def __init__(
        self,
        spec: RuntimeSpec,
        session_id: str,
        session_dir: Path,
        *,
        rest_client: RestContainerLifecycleClient | None = None,
    ) -> None:
        super().__init__(spec, session_id, session_dir)
        safe_name = session_id.replace("/", "-")[:55]
        self._container_name = f"polar-{safe_name}"
        self._container_id: str | None = None
        self._endpoint: SshEndpoint | None = None
        self._tunnel_process: asyncio.subprocess.Process | None = None
        self._tunnel_watchdog_task: asyncio.Task[None] | None = None
        self._recovery_lock = asyncio.Lock()
        self._active_job_dirs: set[str] = set()

        self._rest_config = RestApiConfig.from_dict(spec.kwargs.get("rest_api"))
        self._ssh_config = SshRuntimeConfig.from_dict(spec.kwargs.get("ssh"))
        self._rest_client = rest_client or RestContainerLifecycleClient(self._rest_config)
        self._sync_dirs: list[tuple[str, str]] = self._parse_sync_dirs(
            spec.kwargs.get("sync_dirs")
        )

        # Operation timings (ms)
        self.rest_create_ms: float = 0.0
        self.rest_wait_ms: float = 0.0
        self.rest_ssh_info_ms: float = 0.0
        self.rest_stop_ms: float = 0.0
        self.rest_delete_ms: float = 0.0
        # Recovery counters (useful for observability & testing)
        self.ssh_reconnect_count: int = 0
        self.tunnel_reconnect_count: int = 0

    @staticmethod
    def _parse_sync_dirs(raw: Any) -> list[tuple[str, str]]:
        """Parse ``kwargs.sync_dirs`` entries (``local:remote`` or ``{source, target}``)."""
        pairs: list[tuple[str, str]] = []
        if not raw:
            return pairs
        for item in raw:
            if isinstance(item, dict):
                src = str(item.get("source") or "").strip()
                dst = str(item.get("target") or "").strip()
                if src and dst:
                    pairs.append((src, dst))
            elif isinstance(item, str) and ":" in item:
                parts = item.split(":")
                if len(parts) >= 2 and parts[0].strip() and parts[1].strip():
                    pairs.append((parts[0].strip(), parts[1].strip()))
        return pairs

    @property
    def runtime_id(self) -> str:
        return self._container_id or self._container_name

    @property
    def supports_gpus(self) -> bool:
        return True

    @property
    def supports_cpu_limits(self) -> bool:
        return True

    @property
    def supports_memory_limits(self) -> bool:
        return True

    @property
    def supports_ascend(self) -> bool:
        # Remote container platform handles Ascend NPU allocation/passthrough.
        return True

    @property
    def gateway_url_override(self) -> str | None:
        """Gateway URL reachable from inside the remote sandbox container.

        When SSH reverse port forwarding is enabled, the agent inside the
        container talks to ``http://127.0.0.1:<tunnel_remote_port>``, which
        ssh forwards over the encrypted PEM-authenticated tunnel back to the
        Polar gateway on the Polar host.
        """
        if self._ssh_config.reverse_tunnel_enabled:
            return f"http://127.0.0.1:{self._ssh_config.tunnel_remote_port}"
        return None

    def resolve_host_path(self, runtime_path: str) -> Path | None:
        # Remote container has no shared local bind mount with Polar host.
        return None

    def _resolve_gateway_target(self) -> tuple[str, int]:
        """Resolve Polar gateway host/port that the reverse tunnel forwards to."""
        gateway_url = str(self.spec.kwargs.get("gateway_url") or "").strip()
        if gateway_url:
            parsed = urlparse(gateway_url)
            host = parsed.hostname or self._ssh_config.gateway_target_host
            if host in {"0.0.0.0", "::"}:
                host = "127.0.0.1"
            port = parsed.port or (443 if parsed.scheme == "https" else 80)
            return host, port
        return self._ssh_config.gateway_target_host, self._ssh_config.gateway_target_port

    def _load_ssh_public_key(self) -> str | None:
        if not self._ssh_config.public_key_path:
            return None
        path = Path(self._ssh_config.public_key_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"ssh public key file not found: {path}")
        return path.read_text(encoding="utf-8").strip()

    def _validate_pem_file(self) -> Path:
        pem = Path(self._ssh_config.pem_path).expanduser()
        if not pem.is_file():
            raise FileNotFoundError(f"SSH PEM private key not found: {pem}")
        return pem

    def _base_ssh_args(self, endpoint: SshEndpoint) -> list[str]:
        pem = self._validate_pem_file()
        args = [
            "ssh",
            "-i",
            str(pem),
            "-p",
            str(endpoint.port),
            "-o",
            "BatchMode=yes",
            "-o",
            "IdentitiesOnly=yes",
            "-o",
            f"StrictHostKeyChecking={self._ssh_config.strict_host_key_checking}",
            "-o",
            f"ConnectTimeout={self._ssh_config.connect_timeout_sec}",
            "-o",
            f"ServerAliveInterval={self._ssh_config.server_alive_interval_sec}",
            "-o",
            f"ServerAliveCountMax={self._ssh_config.server_alive_count_max}",
        ]
        if self._ssh_config.strict_host_key_checking.lower() == "no":
            args.extend(["-o", "UserKnownHostsFile=/dev/null"])
        for opt in self._ssh_config.extra_ssh_options:
            args.extend(["-o", opt])
        return args

    def _build_reverse_tunnel_cmd(self, endpoint: SshEndpoint) -> list[str]:
        target_host, target_port = self._resolve_gateway_target()
        cmd = self._base_ssh_args(endpoint)
        cmd.extend(
            [
                "-N",
                "-T",
                "-o",
                "ExitOnForwardFailure=yes",
                "-R",
                f"127.0.0.1:{self._ssh_config.tunnel_remote_port}:{target_host}:{target_port}",
                f"{endpoint.user}@{endpoint.host}",
            ]
        )
        return cmd

    def _build_exec_cmd(
        self,
        endpoint: SshEndpoint,
        command: str,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
    ) -> list[str]:
        remote_parts: list[str] = []
        if env:
            for key, value in env.items():
                remote_parts.append(f"export {key}={shlex.quote(str(value))}")
        effective_cwd = cwd or self.spec.workdir
        if effective_cwd:
            remote_parts.append(f"cd {shlex.quote(effective_cwd)}")
        remote_parts.append(command)
        wrapped = " && ".join(remote_parts)
        cmd = self._base_ssh_args(endpoint)
        cmd.extend(["-T", f"{endpoint.user}@{endpoint.host}", f"bash -lc {shlex.quote(wrapped)}"])
        return cmd

    def _build_detached_run_script(
        self,
        job_dir: str,
        command: str,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
    ) -> str:
        """Build the self-contained bash script executed detached inside the container."""
        quoted_job_dir = shlex.quote(job_dir)
        lines = [
            "#!/usr/bin/env bash",
            f"_JOB_DIR={quoted_job_dir}",
            'echo $$ > "$_JOB_DIR/pid"',
            "_polar_write_rc() {",
            '  printf "%s\\n" "$1" > "$_JOB_DIR/rc.tmp"',
            '  mv -f "$_JOB_DIR/rc.tmp" "$_JOB_DIR/rc"',
            "}",
            "trap '_polar_write_rc 143; exit 143' TERM",
        ]
        if env:
            for key, value in env.items():
                lines.append(f"export {key}={shlex.quote(str(value))}")
        effective_cwd = cwd or self.spec.workdir
        if effective_cwd:
            lines.append(
                f"cd {shlex.quote(effective_cwd)} || {{ _rc=$?; _polar_write_rc \"$_rc\"; exit \"$_rc\"; }}"
            )
        lines.append(f"bash -c {shlex.quote(command)}")
        lines.append("_rc=$?")
        lines.append('_polar_write_rc "$_rc"')
        lines.append('exit "$_rc"')
        return "\n".join(lines) + "\n"

    async def _probe_ssh_once(self, endpoint: SshEndpoint) -> tuple[bool, str]:
        cmd = self._base_ssh_args(endpoint)
        cmd.extend(["-T", f"{endpoint.user}@{endpoint.host}", "true"])
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
        )
        timeout = float(self._ssh_config.connect_timeout_sec + 5)
        try:
            _, stderr_bytes = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        except asyncio.TimeoutError:
            with suppress(ProcessLookupError):
                proc.kill()
            with suppress(Exception):
                await proc.wait()
            return False, f"probe timed out after {timeout}s"
        if proc.returncode == 0:
            return True, ""
        err = stderr_bytes.decode(errors="replace").strip() if stderr_bytes else ""
        return False, err or f"exit_code={proc.returncode}"

    async def _wait_for_ssh_ready(
        self,
        endpoint: SshEndpoint,
        *,
        timeout_sec: float | None = None,
    ) -> None:
        effective_timeout = (
            self._ssh_config.ssh_ready_timeout_sec
            if timeout_sec is None
            else max(1.0, min(self._ssh_config.ssh_ready_timeout_sec, timeout_sec))
        )
        deadline = _time_module.monotonic() + effective_timeout
        last_err = ""
        while True:
            ok, err = await self._probe_ssh_once(endpoint)
            if ok:
                return
            last_err = err
            remaining = deadline - _time_module.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"SSH did not become ready on {endpoint.user}@{endpoint.host}:{endpoint.port} "
                    f"within {effective_timeout:.1f}s (last error: {last_err})"
                )
            await asyncio.sleep(min(self._ssh_config.ssh_ready_interval_sec, remaining))

    async def _assert_container_alive(self) -> None:
        """Fail fast if REST reports the remote container has died or disappeared."""
        container_id = self._container_id
        if not container_id:
            return
        try:
            status, detail = await self._rest_client.get_container_status(container_id)
        except ContainerNotFoundError as exc:
            raise RuntimeError(
                f"remote container {container_id} no longer exists (404)"
            ) from exc
        except Exception as exc:
            # Transient REST outage should not falsely kill an alive container.
            logger.warning(
                "Could not verify container status for %s during SSH recovery: %s",
                container_id,
                exc,
            )
            return
        if status in self._rest_config.failed_statuses:
            raise RuntimeError(
                f"remote container {container_id} is no longer running (status={status!r}"
                + (f", {detail}" if detail else "")
                + ")"
            )

    async def _refresh_ssh_endpoint(self) -> SshEndpoint:
        """Query REST for potentially updated SSH host/port after a disconnect."""
        container_id = self._container_id
        if container_id:
            try:
                refreshed = await self._rest_client.get_container_ssh_info(
                    container_id,
                    default_user=self._ssh_config.user,
                )
                if refreshed != self._endpoint:
                    logger.info(
                        "Refreshed SSH endpoint for %s: %s -> %s",
                        container_id,
                        self._endpoint,
                        refreshed,
                    )
                self._endpoint = refreshed
                return refreshed
            except Exception as exc:
                logger.warning(
                    "Failed to refresh SSH endpoint for %s (keeping previous endpoint): %s",
                    container_id,
                    exc,
                )
        return self._require_endpoint()

    async def _recover_ssh_connection(self, *, deadline: float | None = None) -> SshEndpoint:
        """Serialize SSH disconnect recovery across concurrent callers."""
        async with self._recovery_lock:
            if self._destroyed:
                raise RuntimeError("remote_ssh runtime was destroyed")

            # Fast path: another coroutine may have just recovered the connection.
            if self._endpoint is not None:
                ok, _ = await self._probe_ssh_once(self._endpoint)
                if ok:
                    return self._endpoint

            await self._assert_container_alive()
            endpoint = await self._refresh_ssh_endpoint()

            remaining: float | None = None
            if deadline is not None:
                remaining = deadline - _time_module.monotonic()
                if remaining <= 0:
                    raise TimeoutError("execution deadline expired while recovering SSH")

            await self._wait_for_ssh_ready(endpoint, timeout_sec=remaining)
            self.ssh_reconnect_count += 1
            logger.info(
                "SSH connection recovered for %s (%s@%s:%d, reconnects=%d)",
                self.runtime_id,
                endpoint.user,
                endpoint.host,
                endpoint.port,
                self.ssh_reconnect_count,
            )

            # Best-effort immediate tunnel check; watchdog handles prolonged port-release waits.
            if self._ssh_config.reverse_tunnel_enabled and (
                self._tunnel_process is None or self._tunnel_process.returncode is not None
            ):
                try:
                    await self._start_reverse_tunnel(endpoint)
                    self.tunnel_reconnect_count += 1
                except Exception as exc:
                    logger.warning(
                        "Immediate reverse tunnel restart failed for %s (watchdog will retry): %s",
                        self.runtime_id,
                        exc,
                    )
            return endpoint

    async def _start_reverse_tunnel(self, endpoint: SshEndpoint) -> None:
        if not self._ssh_config.reverse_tunnel_enabled:
            return
        cmd = self._build_reverse_tunnel_cmd(endpoint)
        logger.info(
            "Starting SSH reverse tunnel for %s: container 127.0.0.1:%d -> Polar %s:%d",
            self.runtime_id,
            self._ssh_config.tunnel_remote_port,
            *self._resolve_gateway_target(),
        )
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        self._tunnel_process = proc
        # Briefly wait to catch immediate ExitOnForwardFailure errors.
        await asyncio.sleep(0.5)
        if proc.returncode is not None:
            _, stderr_bytes = await proc.communicate()
            err = stderr_bytes.decode(errors="replace").strip() if stderr_bytes else ""
            self._tunnel_process = None
            raise RuntimeError(
                f"SSH reverse tunnel exited immediately (rc={proc.returncode}): {err}"
            )

    def _start_tunnel_watchdog(self) -> None:
        if not self._ssh_config.reverse_tunnel_enabled:
            return
        if self._tunnel_watchdog_task is not None and not self._tunnel_watchdog_task.done():
            return
        self._tunnel_watchdog_task = asyncio.create_task(
            self._tunnel_watchdog(),
            name=f"polar-ssh-tunnel-{self.session_id}",
        )

    async def _tunnel_watchdog(self) -> None:
        """Monitor the SSH reverse tunnel and automatically reconnect on drop."""
        consecutive_failures = 0
        base_interval = max(0.2, float(self._ssh_config.tunnel_reconnect_interval_sec))
        max_backoff = max(base_interval, float(self._ssh_config.tunnel_reconnect_max_backoff_sec))

        while not self._destroyed:
            proc = self._tunnel_process
            if proc is not None and proc.returncode is None:
                rc = await proc.wait()
                if self._destroyed:
                    return
                logger.warning(
                    "SSH reverse tunnel exited unexpectedly for %s (rc=%s); reconnecting",
                    self.runtime_id,
                    rc,
                )
                if self._tunnel_process is proc:
                    self._tunnel_process = None

            if self._destroyed:
                return

            consecutive_failures += 1
            delay = min(base_interval * (2 ** min(consecutive_failures - 1, 4)), max_backoff)
            await asyncio.sleep(delay)
            if self._destroyed:
                return

            try:
                if consecutive_failures >= 2:
                    await self._assert_container_alive()
                    endpoint = await self._refresh_ssh_endpoint()
                else:
                    endpoint = self._require_endpoint()
                # Another caller (e.g. _recover_ssh_connection) may already have restarted it.
                if self._tunnel_process is not None and self._tunnel_process.returncode is None:
                    consecutive_failures = 0
                    continue
                await self._start_reverse_tunnel(endpoint)
                self.tunnel_reconnect_count += 1
                consecutive_failures = 0
                logger.info(
                    "SSH reverse tunnel recovered for %s (reconnects=%d)",
                    self.runtime_id,
                    self.tunnel_reconnect_count,
                )
            except asyncio.CancelledError:
                return
            except RuntimeError as exc:
                # Container confirmed dead/deleted by REST -> stop reconnecting.
                if "no longer" in str(exc):
                    logger.error(
                        "Stopping reverse tunnel watchdog for %s: %s",
                        self.runtime_id,
                        exc,
                    )
                    return
                logger.warning(
                    "Reverse tunnel reconnect attempt %d failed for %s: %s",
                    consecutive_failures,
                    self.runtime_id,
                    exc,
                )
            except Exception as exc:
                logger.warning(
                    "Reverse tunnel reconnect attempt %d failed for %s: %s",
                    consecutive_failures,
                    self.runtime_id,
                    exc,
                )

    async def _stop_reverse_tunnel(self) -> None:
        watchdog = self._tunnel_watchdog_task
        self._tunnel_watchdog_task = None
        if watchdog is not None:
            watchdog.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await watchdog

        proc = self._tunnel_process
        self._tunnel_process = None
        if proc is None:
            return
        if proc.returncode is None:
            with suppress(ProcessLookupError):
                proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=5.0)
            except asyncio.TimeoutError:
                with suppress(ProcessLookupError):
                    proc.kill()
                with suppress(Exception):
                    await proc.wait()

    async def _ensure_remote_session_dirs(self) -> None:
        dirs = [
            RUNTIME_SESSION_DIR,
            RUNTIME_ARTIFACTS_DIR,
            RUNTIME_LOGS_DIR,
            RUNTIME_AGENT_LOG_DIR,
            RUNTIME_EVAL_LOG_DIR,
            RUNTIME_EVAL_ARTIFACT_DIR,
            _REMOTE_EXEC_JOBS_DIR,
        ]
        if self.spec.workdir:
            dirs.append(self.spec.workdir)
        mkdir_cmd = "mkdir -p " + " ".join(shlex.quote(d) for d in dirs)
        result = await self._exec_direct(mkdir_cmd, cwd="/", timeout_sec=60.0)
        if result.return_code != 0:
            raise RuntimeError(
                f"failed to initialize remote session directories (rc={result.return_code}): "
                f"{result.stderr}"
            )

    async def _cleanup_container(self, container_id: str | None) -> None:
        """Stop reverse tunnel and asynchronously stop + delete one remote container."""
        await self._stop_reverse_tunnel()
        if not container_id:
            return

        t0 = _time_module.monotonic()
        try:
            await self._rest_client.stop_container(container_id)
        except Exception:
            logger.warning("REST stop_container failed for %s", container_id, exc_info=True)
        finally:
            self.rest_stop_ms += (_time_module.monotonic() - t0) * 1000.0

        t1 = _time_module.monotonic()
        try:
            await self._rest_client.delete_container(container_id)
        except Exception:
            logger.warning("REST delete_container failed for %s", container_id, exc_info=True)
        finally:
            self.rest_delete_ms += (_time_module.monotonic() - t1) * 1000.0

    async def start(self) -> None:
        if self._destroyed:
            raise RuntimeError("remote_ssh runtime was already destroyed")

        self._validate_pem_file()
        ssh_public_key = self._load_ssh_public_key()
        max_attempts = max(1, int(self._rest_config.create_max_attempts))
        backoff_sec = max(0.0, float(self._rest_config.create_retry_backoff_sec))
        last_exc: Exception | None = None

        for attempt in range(1, max_attempts + 1):
            if self._destroyed:
                raise RuntimeError("remote_ssh runtime was destroyed during start")
            attempt_name = (
                self._container_name
                if attempt == 1
                else f"{self._container_name}-r{attempt}"
            )
            self._container_id = None
            self._endpoint = None
            try:
                # Step 1: async container creation via RESTful API
                t0 = _time_module.monotonic()
                self._container_id = await self._rest_client.create_container(
                    name=attempt_name,
                    image=self.spec.image,
                    env=dict(self.spec.env),
                    cpus=self.spec.cpus,
                    memory_mb=self.spec.memory_mb,
                    gpus=self.spec.gpus,
                    workdir=self.spec.workdir,
                    ssh_public_key=ssh_public_key,
                    metadata={
                        "session_id": self.session_id,
                        "runtime_name": attempt_name,
                        "attempt": attempt,
                    },
                )
                self.rest_create_ms += (_time_module.monotonic() - t0) * 1000.0

                # Step 2: poll status until container is running (may take 5-10 min)
                t1 = _time_module.monotonic()
                await self._rest_client.wait_until_running(self._container_id)
                self.rest_wait_ms += (_time_module.monotonic() - t1) * 1000.0

                # Step 3: query SSH connection info
                t2 = _time_module.monotonic()
                self._endpoint = await self._rest_client.get_container_ssh_info(
                    self._container_id,
                    default_user=self._ssh_config.user,
                )
                self.rest_ssh_info_ms += (_time_module.monotonic() - t2) * 1000.0

                # Step 4: verify SSH reachability, establish reverse tunnel + watchdog, init dirs
                await self._wait_for_ssh_ready(self._endpoint)
                await self._start_reverse_tunnel(self._endpoint)
                self._start_tunnel_watchdog()
                await self._ensure_remote_session_dirs()

                # Step 5: sync read-only/runtime directories that local Docker used to bind-mount
                for local_src, remote_dst in self._sync_dirs:
                    src_path = Path(local_src)
                    if src_path.is_dir():
                        await self.upload_dir(str(src_path), remote_dst)
                    elif src_path.is_file():
                        await self.upload_file(str(src_path), remote_dst)
                    else:
                        logger.warning(
                            "remote_ssh sync_dirs source missing, skipping: %s -> %s",
                            local_src,
                            remote_dst,
                        )
                return
            except asyncio.CancelledError:
                failed_id = self._container_id
                self._container_id = None
                self._endpoint = None
                self._destroyed = True
                await self._cleanup_container(failed_id)
                raise
            except Exception as exc:
                last_exc = exc
                failed_id = self._container_id
                self._container_id = None
                self._endpoint = None
                logger.warning(
                    "remote_ssh start attempt %d/%d failed (name=%s container_id=%s): %s",
                    attempt,
                    max_attempts,
                    attempt_name,
                    failed_id,
                    exc,
                )
                await self._cleanup_container(failed_id)
                if attempt < max_attempts and not self._destroyed:
                    if backoff_sec > 0:
                        await asyncio.sleep(backoff_sec)
                else:
                    self._destroyed = True
                    raise RuntimeError(
                        f"remote_ssh runtime failed to start after {max_attempts} attempt(s): {last_exc}"
                    ) from last_exc

    async def stop(self) -> None:
        if self._destroyed:
            return
        self._destroyed = True
        container_id = self._container_id
        self._container_id = None
        self._endpoint = None
        self._active_job_dirs.clear()
        await self._cleanup_container(container_id)

    async def cancel(self) -> None:
        """Kill any running detached remote jobs, then tear down local process and container."""
        for job_dir in list(self._active_job_dirs):
            with suppress(Exception):
                await self._kill_remote_job(job_dir)
        self._active_job_dirs.clear()
        await super().cancel()

    def _require_endpoint(self) -> SshEndpoint:
        if self._endpoint is None:
            raise RuntimeError("remote_ssh runtime has not been started")
        return self._endpoint

    async def _exec_direct(
        self,
        command: str,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: float | None = None,
    ) -> ExecResult:
        endpoint = self._require_endpoint()
        cmd = self._build_exec_cmd(endpoint, command, cwd=cwd, env=env)
        rc, stdout, stderr = await self._run_local_command(
            *cmd, timeout=timeout_sec, capture=True
        )
        return ExecResult(stdout=stdout, stderr=stderr, return_code=rc)

    async def _kill_remote_job(self, job_dir: str) -> None:
        if self._endpoint is None:
            return
        q = shlex.quote(job_dir)
        kill_cmd = (
            f"if [ -s {q}/pid ]; then "
            f"_p=$(cat {q}/pid 2>/dev/null || true); "
            f'[ -n "$_p" ] && kill -TERM -- -"$_p" "$_p" 2>/dev/null || true; '
            f"sleep 1; "
            f'[ -n "$_p" ] && kill -KILL -- -"$_p" "$_p" 2>/dev/null || true; '
            f"fi"
        )
        with suppress(Exception):
            await self._run_ssh_stream(kill_cmd, timeout=15.0, retry_on_disconnect=False)

    async def _fetch_remote_job_output(self, job_dir: str) -> tuple[str | None, str | None]:
        q = shlex.quote(job_dir)
        fetch_cmd = (
            f"touch {q}/stdout {q}/stderr && "
            f"tar -czf - -C {q} stdout stderr"
        )
        rc, stdout_bytes, stderr_bytes = await self._run_ssh_stream(
            fetch_cmd,
            timeout=300.0,
            retry_on_disconnect=True,
        )
        if rc != 0:
            raise RuntimeError(
                f"failed to fetch detached job output from {job_dir} (rc={rc}): "
                f"{stderr_bytes.decode(errors='replace')}"
            )
        out_text: str | None = None
        err_text: str | None = None
        with tarfile.open(fileobj=io.BytesIO(stdout_bytes), mode="r:gz") as tf:
            for member in tf.getmembers():
                extracted = tf.extractfile(member)
                if extracted is None:
                    continue
                text = extracted.read().decode(errors="replace")
                if member.name.endswith("stdout"):
                    out_text = text or None
                elif member.name.endswith("stderr"):
                    err_text = text or None
        # Best-effort cleanup of job directory after logs are safely fetched.
        with suppress(Exception):
            await self._run_ssh_stream(
                f"rm -rf {q}",
                timeout=30.0,
                retry_on_disconnect=False,
            )
        return out_text, err_text

    async def _exec_detached(
        self,
        command: str,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: float | None = None,
    ) -> ExecResult:
        """Run a command detached inside the container so SSH drops never kill it."""
        job_id = uuid.uuid4().hex[:16]
        job_dir = f"{_REMOTE_EXEC_JOBS_DIR}/{job_id}"
        q = shlex.quote(job_dir)
        deadline = None if timeout_sec is None else _time_module.monotonic() + timeout_sec

        script_bytes = self._build_detached_run_script(
            job_dir, command, cwd=cwd, env=env
        ).encode("utf-8")

        # 1. Idempotent detached launch (retried automatically on SSH rc=255)
        launch_cmd = (
            f"mkdir -p {q} && "
            f"if [ ! -f {q}/pid ] && [ ! -f {q}/rc ]; then "
            f"cat > {q}/run.sh && chmod +x {q}/run.sh && "
            f"if command -v setsid >/dev/null 2>&1; then "
            f"nohup setsid bash -l {q}/run.sh > {q}/stdout 2> {q}/stderr < /dev/null & "
            f"else "
            f"nohup bash -l {q}/run.sh > {q}/stdout 2> {q}/stderr < /dev/null & "
            f"fi; "
            f"for _i in $(seq 1 50); do "
            f"[ -s {q}/pid ] || [ -f {q}/rc ] && break; "
            f"sleep 0.1; "
            f"done; "
            f"else cat > /dev/null; fi"
        )
        rc, _, stderr_bytes = await self._run_ssh_stream(
            launch_cmd,
            input_bytes=script_bytes,
            timeout=60.0,
            retry_on_disconnect=True,
        )
        if rc != 0:
            raise RuntimeError(
                f"failed to launch detached remote job {job_id} (rc={rc}): "
                f"{stderr_bytes.decode(errors='replace')}"
            )

        self._active_job_dirs.add(job_dir)
        wait_cmd = (
            f"while [ ! -f {q}/rc ]; do "
            f"if [ -s {q}/pid ]; then "
            f"_p=$(cat {q}/pid 2>/dev/null || true); "
            f'if [ -n "$_p" ] && ! kill -0 "$_p" 2>/dev/null; then '
            f"sleep 0.2; "
            f"if [ ! -f {q}/rc ]; then "
            f"printf '137\\n' > {q}/rc.tmp && mv -f {q}/rc.tmp {q}/rc; "
            f"fi; break; "
            f"fi; "
            f"fi; "
            f"sleep 1; "
            f"done; "
            f"cat {q}/rc"
        )

        # 2. Blocking wait with automatic SSH reconnect and re-attach on rc=255
        job_rc: int | None = None
        try:
            while True:
                remaining: float | None = None
                if deadline is not None:
                    remaining = deadline - _time_module.monotonic()
                    if remaining <= 0:
                        await self._kill_remote_job(job_dir)
                        out_text, err_text = await self._safe_fetch_partial_output(job_dir)
                        return ExecResult(stdout=out_text, stderr=err_text, return_code=-1)

                endpoint = self._require_endpoint()
                ssh_cmd = self._base_ssh_args(endpoint)
                ssh_cmd.extend(["-T", f"{endpoint.user}@{endpoint.host}", wait_cmd])
                wait_rc, wait_out, wait_err = await self._run_local_command(
                    *ssh_cmd,
                    timeout=remaining,
                    capture=True,
                )

                if wait_rc == -1:
                    await self._kill_remote_job(job_dir)
                    out_text, err_text = await self._safe_fetch_partial_output(job_dir)
                    return ExecResult(stdout=out_text, stderr=err_text, return_code=-1)

                if wait_rc == 0:
                    text = (wait_out or "").strip()
                    if not text:
                        raise RuntimeError(f"remote job {job_id} returned empty exit code")
                    job_rc = int(text.splitlines()[-1].strip())
                    break

                if wait_rc == _SSH_TRANSPORT_ERROR_RC:
                    if self._destroyed:
                        return ExecResult(
                            stdout=None,
                            stderr="runtime stopped during SSH disconnect",
                            return_code=-1,
                        )
                    logger.warning(
                        "SSH disconnected while waiting for remote job %s on %s (%s); "
                        "recovering connection and re-attaching",
                        job_id,
                        self.runtime_id,
                        (wait_err or "").strip(),
                    )
                    await self._recover_ssh_connection(deadline=deadline)
                    continue

                raise RuntimeError(
                    f"remote job wait failed for {job_id} (ssh_rc={wait_rc}): "
                    f"{(wait_err or '').strip()}"
                )

            # 3. Fetch full stdout/stderr once job completed
            out_text, err_text = await self._fetch_remote_job_output(job_dir)
            return ExecResult(stdout=out_text, stderr=err_text, return_code=job_rc)
        finally:
            self._active_job_dirs.discard(job_dir)

    async def _safe_fetch_partial_output(
        self, job_dir: str
    ) -> tuple[str | None, str | None]:
        try:
            return await self._fetch_remote_job_output(job_dir)
        except Exception:
            return None, None

    async def exec(
        self,
        command: str,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: float | None = None,
    ) -> ExecResult:
        if self._ssh_config.exec_detached:
            return await self._exec_detached(
                command, cwd=cwd, env=env, timeout_sec=timeout_sec
            )
        return await self._exec_direct(
            command, cwd=cwd, env=env, timeout_sec=timeout_sec
        )

    async def _run_ssh_stream_once(
        self,
        remote_command: str,
        *,
        input_bytes: bytes | None = None,
        timeout: float = 300.0,
    ) -> tuple[int, bytes, bytes]:
        endpoint = self._require_endpoint()
        cmd = self._base_ssh_args(endpoint)
        cmd.extend(["-T", f"{endpoint.user}@{endpoint.host}", remote_command])
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE if input_bytes is not None else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout_bytes, stderr_bytes = await asyncio.wait_for(
                proc.communicate(input=input_bytes),
                timeout=timeout,
            )
        except asyncio.TimeoutError:
            with suppress(ProcessLookupError):
                proc.kill()
            with suppress(Exception):
                await proc.wait()
            raise TimeoutError(f"SSH stream command timed out after {timeout}s")
        return proc.returncode or 0, stdout_bytes, stderr_bytes

    async def _run_ssh_stream(
        self,
        remote_command: str,
        *,
        input_bytes: bytes | None = None,
        timeout: float = 300.0,
        retry_on_disconnect: bool = True,
    ) -> tuple[int, bytes, bytes]:
        max_attempts = (
            max(1, int(self._ssh_config.ssh_retry_attempts))
            if retry_on_disconnect
            else 1
        )
        backoff = max(0.0, float(self._ssh_config.ssh_retry_backoff_sec))

        rc = 0
        stdout_bytes = b""
        stderr_bytes = b""
        for attempt in range(1, max_attempts + 1):
            rc, stdout_bytes, stderr_bytes = await self._run_ssh_stream_once(
                remote_command,
                input_bytes=input_bytes,
                timeout=timeout,
            )
            if rc != _SSH_TRANSPORT_ERROR_RC or attempt >= max_attempts or self._destroyed:
                return rc, stdout_bytes, stderr_bytes

            logger.warning(
                "SSH transport disconnect (rc=255) on %s (attempt %d/%d): %s; recovering",
                self.runtime_id,
                attempt,
                max_attempts,
                stderr_bytes.decode(errors="replace").strip(),
            )
            await self._recover_ssh_connection()
            if backoff > 0:
                await asyncio.sleep(min(backoff * attempt, 15.0))

        return rc, stdout_bytes, stderr_bytes

    async def upload_file(self, local_path: str, remote_path: str) -> None:
        source = Path(local_path)
        if not source.is_file():
            raise FileNotFoundError(f"source file does not exist: {local_path}")
        remote_dir = os.path.dirname(remote_path) or "/"
        remote_name = os.path.basename(remote_path)

        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            tf.add(source, arcname=remote_name)

        remote_cmd = f"mkdir -p {shlex.quote(remote_dir)} && tar -xzf - -C {shlex.quote(remote_dir)}"
        rc, _, stderr = await self._run_ssh_stream(
            remote_cmd, input_bytes=buf.getvalue(), retry_on_disconnect=True
        )
        if rc != 0:
            raise RuntimeError(
                f"upload_file {local_path} -> {remote_path} failed (rc={rc}): "
                f"{stderr.decode(errors='replace')}"
            )

    async def upload_dir(self, local_path: str, remote_path: str) -> None:
        source = Path(local_path)
        if not source.is_dir():
            raise FileNotFoundError(f"source directory does not exist: {local_path}")

        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            for child in source.iterdir():
                tf.add(child, arcname=child.name)

        remote_cmd = f"mkdir -p {shlex.quote(remote_path)} && tar -xzf - -C {shlex.quote(remote_path)}"
        rc, _, stderr = await self._run_ssh_stream(
            remote_cmd, input_bytes=buf.getvalue(), retry_on_disconnect=True
        )
        if rc != 0:
            raise RuntimeError(
                f"upload_dir {local_path} -> {remote_path} failed (rc={rc}): "
                f"{stderr.decode(errors='replace')}"
            )

    async def download_file(self, remote_path: str, local_path: str) -> None:
        remote_dir = os.path.dirname(remote_path) or "/"
        remote_name = os.path.basename(remote_path)
        remote_cmd = f"tar -czf - -C {shlex.quote(remote_dir)} {shlex.quote(remote_name)}"
        rc, stdout, stderr = await self._run_ssh_stream(
            remote_cmd, retry_on_disconnect=True
        )
        if rc != 0:
            raise RuntimeError(
                f"download_file {remote_path} -> {local_path} failed (rc={rc}): "
                f"{stderr.decode(errors='replace')}"
            )
        target = Path(local_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(stdout), mode="r:gz") as tf:
            member = tf.getmembers()[0]
            extracted = tf.extractfile(member)
            if extracted is None:
                raise RuntimeError(f"downloaded archive missing file payload for {remote_path}")
            target.write_bytes(extracted.read())

    async def download_dir(self, remote_path: str, local_path: str) -> None:
        remote_cmd = f"tar -czf - -C {shlex.quote(remote_path)} ."
        rc, stdout, stderr = await self._run_ssh_stream(
            remote_cmd, retry_on_disconnect=True
        )
        if rc != 0:
            raise RuntimeError(
                f"download_dir {remote_path} -> {local_path} failed (rc={rc}): "
                f"{stderr.decode(errors='replace')}"
            )
        target = Path(local_path)
        target.mkdir(parents=True, exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(stdout), mode="r:gz") as tf:
            tf.extractall(path=target, filter="data")
