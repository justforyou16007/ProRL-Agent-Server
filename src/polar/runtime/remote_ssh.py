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
  ``get_container_ssh_info`` on start, and ``stop_container`` ->
  ``delete_container`` on stop.
- Model traffic from inside the sandbox container flows over an SSH reverse
  port-forward (``ssh -N -R 127.0.0.1:<tunnel_port>:<gateway_host>:<gateway_port>``)
  back to the Polar gateway, which then forwards directly to the training-side
  vLLM proxy.
- Because the sandbox runs on a remote host without a local bind mount for
  ``/polar/session`` or ``/opt/canonical``, ``start()`` creates
  ``/polar/session/{artifacts,logs/agent,logs/eval,eval_artifacts}`` and syncs
  any configured ``sync_dirs`` (such as ``operator_runtime``) into the container
  over SSH.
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
    RestApiConfig,
    RestContainerLifecycleClient,
    SshEndpoint,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class SshRuntimeConfig:
    """SSH + PEM authentication and reverse tunnel configuration."""

    pem_path: str
    user: str = "root"
    public_key_path: str | None = None
    strict_host_key_checking: str = "no"
    connect_timeout_sec: int = 15
    ssh_ready_timeout_sec: float = 120.0
    ssh_ready_interval_sec: float = 2.0
    server_alive_interval_sec: int = 30
    server_alive_count_max: int = 6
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

    async def _wait_for_ssh_ready(self, endpoint: SshEndpoint) -> None:
        deadline = _time_module.monotonic() + self._ssh_config.ssh_ready_timeout_sec
        last_err = ""
        while True:
            cmd = self._base_ssh_args(endpoint)
            cmd.extend(["-T", f"{endpoint.user}@{endpoint.host}", "true"])
            rc, _, stderr = await self._run_local_command(
                *cmd, capture=True, timeout=float(self._ssh_config.connect_timeout_sec + 5)
            )
            if rc == 0:
                return
            last_err = (stderr or f"exit_code={rc}").strip()
            remaining = deadline - _time_module.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"SSH did not become ready on {endpoint.user}@{endpoint.host}:{endpoint.port} "
                    f"within {self._ssh_config.ssh_ready_timeout_sec}s (last error: {last_err})"
                )
            await asyncio.sleep(min(self._ssh_config.ssh_ready_interval_sec, remaining))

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

    async def _stop_reverse_tunnel(self) -> None:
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
        ]
        if self.spec.workdir:
            dirs.append(self.spec.workdir)
        mkdir_cmd = "mkdir -p " + " ".join(shlex.quote(d) for d in dirs)
        result = await self.exec(mkdir_cmd, cwd="/", timeout_sec=60.0)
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

                # Step 4: verify SSH reachability, establish reverse tunnel, init dirs
                await self._wait_for_ssh_ready(self._endpoint)
                await self._start_reverse_tunnel(self._endpoint)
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
        await self._cleanup_container(container_id)

    def _require_endpoint(self) -> SshEndpoint:
        if self._endpoint is None:
            raise RuntimeError("remote_ssh runtime has not been started")
        return self._endpoint

    async def exec(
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

    async def _run_ssh_stream(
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
        rc, _, stderr = await self._run_ssh_stream(remote_cmd, input_bytes=buf.getvalue())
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
        rc, _, stderr = await self._run_ssh_stream(remote_cmd, input_bytes=buf.getvalue())
        if rc != 0:
            raise RuntimeError(
                f"upload_dir {local_path} -> {remote_path} failed (rc={rc}): "
                f"{stderr.decode(errors='replace')}"
            )

    async def download_file(self, remote_path: str, local_path: str) -> None:
        remote_dir = os.path.dirname(remote_path) or "/"
        remote_name = os.path.basename(remote_path)
        remote_cmd = f"tar -czf - -C {shlex.quote(remote_dir)} {shlex.quote(remote_name)}"
        rc, stdout, stderr = await self._run_ssh_stream(remote_cmd)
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
        rc, stdout, stderr = await self._run_ssh_stream(remote_cmd)
        if rc != 0:
            raise RuntimeError(
                f"download_dir {remote_path} -> {local_path} failed (rc={rc}): "
                f"{stderr.decode(errors='replace')}"
            )
        target = Path(local_path)
        target.mkdir(parents=True, exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(stdout), mode="r:gz") as tf:
            tf.extractall(path=target, filter="data")
