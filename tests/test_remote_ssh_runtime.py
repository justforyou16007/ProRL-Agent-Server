"""Unit tests for the async RESTful container client and RemoteSshRuntime."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from polar.runtime.factory import create_runtime
from polar.runtime.models import ExecResult, RuntimeSpec
from polar.runtime.pool import (
    FastInitPoolConfig,
    RemoteSshContainerPool,
    clear_container_pool_registry,
)
from polar.runtime.remote_ssh import RemoteSshRuntime
from polar.runtime.rest_client import (
    RestApiConfig,
    RestContainerLifecycleClient,
    SshEndpoint,
)


def _make_mock_transport(
    containers: dict[str, dict[str, list[object]]],
) -> tuple[httpx.MockTransport, list[tuple[str, str]]]:
    """Build a stateful mock transport simulating async create/stop/delete polling.

    Each container entry in ``containers`` maps phase name (``start``, ``stop``,
    ``delete``) to a sequence of status strings or HTTP status codes (e.g. 404).
    """
    calls: list[tuple[str, str]] = []
    created_ids = list(containers.keys())
    create_idx = {"i": 0}
    phase: dict[str, str] = {}
    phase_idx: dict[tuple[str, str], int] = {}

    def _next_status(cid: str) -> httpx.Response:
        cur_phase = phase.get(cid, "start")
        seq = containers[cid][cur_phase]
        key = (cid, cur_phase)
        idx = min(phase_idx.get(key, 0), len(seq) - 1)
        phase_idx[key] = idx + 1
        item = seq[idx]
        if item == 404:
            return httpx.Response(404, json={"error": "not found"})
        if isinstance(item, int):
            return httpx.Response(item, json={"error": f"http {item}"})
        return httpx.Response(200, json={"status": str(item)})

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path))
        path = request.url.path
        if request.method == "POST" and path == "/api/v1/containers":
            cid = created_ids[create_idx["i"]]
            create_idx["i"] += 1
            phase[cid] = "start"
            return httpx.Response(200, json={"container_id": cid})
        for cid in created_ids:
            if request.method == "GET" and path == f"/api/v1/containers/{cid}/status":
                return _next_status(cid)
            if request.method == "GET" and path == f"/api/v1/containers/{cid}/ssh":
                return httpx.Response(
                    200,
                    json={"data": {"ssh": {"host": "10.20.30.40", "port": 2222, "user": "root"}}},
                )
            if request.method == "POST" and path == f"/api/v1/containers/{cid}/stop":
                phase[cid] = "stop"
                return httpx.Response(202, json={"accepted": True})
            if request.method == "DELETE" and path == f"/api/v1/containers/{cid}":
                phase[cid] = "delete"
                return httpx.Response(202, json={"accepted": True})
        return httpx.Response(404, json={"error": "not found"})

    return httpx.MockTransport(handler), calls


def test_rest_client_async_lifecycle_polls_create_stop_delete():
    transport, calls = _make_mock_transport(
        {
            "ctr-123": {
                "start": ["pending", 502, "starting", "running"],
                "stop": ["stopping", "stopped"],
                "delete": ["deleting", 404],
            }
        }
    )
    cfg = RestApiConfig(
        base_url="http://mock-container-api.local",
        auth_token="secret-token",
        poll_interval_sec=0.001,
        start_timeout_sec=5.0,
        stop_timeout_sec=5.0,
        delete_timeout_sec=5.0,
        wait_for_stop=True,
        wait_for_delete=True,
        max_consecutive_poll_errors=3,
    )
    client = RestContainerLifecycleClient(cfg, transport=transport)

    async def scenario():
        cid = await client.create_container(
            name="polar-sess-1",
            image="ascendc-tilelang:v1",
            env={"FOO": "bar"},
            ssh_public_key="ssh-ed25519 AAAA test",
        )
        assert cid == "ctr-123"
        status = await client.wait_until_running(cid)
        assert status == "running"
        endpoint = await client.get_container_ssh_info(cid)
        assert endpoint == SshEndpoint(host="10.20.30.40", port=2222, user="root")
        await client.stop_container(cid)
        await client.delete_container(cid)

    asyncio.run(scenario())
    assert calls == [
        ("POST", "/api/v1/containers"),
        ("GET", "/api/v1/containers/ctr-123/status"),
        ("GET", "/api/v1/containers/ctr-123/status"),
        ("GET", "/api/v1/containers/ctr-123/status"),
        ("GET", "/api/v1/containers/ctr-123/status"),
        ("GET", "/api/v1/containers/ctr-123/ssh"),
        ("POST", "/api/v1/containers/ctr-123/stop"),
        ("GET", "/api/v1/containers/ctr-123/status"),
        ("GET", "/api/v1/containers/ctr-123/status"),
        ("DELETE", "/api/v1/containers/ctr-123"),
        ("GET", "/api/v1/containers/ctr-123/status"),
        ("GET", "/api/v1/containers/ctr-123/status"),
    ]


def test_rest_client_wait_fails_on_failed_status():
    transport, _ = _make_mock_transport(
        {"ctr-123": {"start": ["pending", "failed"], "stop": ["stopped"], "delete": [404]}}
    )
    cfg = RestApiConfig(
        base_url="http://mock-container-api.local",
        poll_interval_sec=0.001,
        start_timeout_sec=5.0,
    )
    client = RestContainerLifecycleClient(cfg, transport=transport)

    with pytest.raises(RuntimeError, match="failed"):
        asyncio.run(client.wait_until_running("ctr-123"))


def test_remote_ssh_runtime_factory_and_tunnel_commands(tmp_path: Path):
    pem = tmp_path / "sandbox.pem"
    pem.write_text("DUMMY PEM", encoding="utf-8")

    spec = RuntimeSpec(
        backend="remote_ssh",
        image="ascendc-tilelang:v1",
        workdir="/opt/workspace/agent_workdir",
        kwargs={
            "gateway_url": "http://10.0.0.50:8200",
            "rest_api": {"base_url": "http://mock-api.local"},
            "ssh": {
                "pem_path": str(pem),
                "user": "root",
                "reverse_tunnel_enabled": True,
                "tunnel_remote_port": 18100,
            },
        },
    )
    rt = create_runtime(spec, "sess-abc", tmp_path / "session")
    assert isinstance(rt, RemoteSshRuntime)
    assert rt.gateway_url_override == "http://127.0.0.1:18100"

    endpoint = SshEndpoint(host="10.20.30.40", port=2222, user="root")
    tunnel_cmd = rt._build_reverse_tunnel_cmd(endpoint)
    assert "-i" in tunnel_cmd and str(pem) in tunnel_cmd
    assert "-R" in tunnel_cmd
    assert "127.0.0.1:18100:10.0.0.50:8200" in tunnel_cmd
    assert "root@10.20.30.40" in tunnel_cmd

    exec_cmd = rt._build_exec_cmd(endpoint, "echo hi", cwd="/tmp", env={"K": "v"})
    assert "-i" in exec_cmd and "-p" in exec_cmd and "2222" in exec_cmd
    assert "export K=v" in exec_cmd[-1]
    assert "cd /tmp" in exec_cmd[-1]


def test_remote_ssh_runtime_recreates_on_failed_start_and_cleans_up(tmp_path: Path):
    pem = tmp_path / "sandbox.pem"
    pem.write_text("DUMMY PEM", encoding="utf-8")
    transport, calls = _make_mock_transport(
        {
            "ctr-bad": {
                "start": ["pending", "failed"],
                "stop": ["stopped"],
                "delete": ["deleting", 404],
            },
            "ctr-good": {
                "start": ["pending", "running"],
                "stop": ["stopping", "stopped"],
                "delete": ["deleting", "deleted"],
            },
        }
    )

    spec = RuntimeSpec(
        backend="remote_ssh",
        image="ascendc-tilelang:v1",
        workdir="/opt/workspace/agent_workdir",
        kwargs={
            "gateway_url": "http://127.0.0.1:8200",
            "rest_api": {
                "base_url": "http://mock-api.local",
                "poll_interval_sec": 0.001,
                "create_max_attempts": 2,
                "create_retry_backoff_sec": 0.0,
            },
            "ssh": {
                "pem_path": str(pem),
                "user": "root",
                "reverse_tunnel_enabled": True,
                "tunnel_remote_port": 18100,
            },
        },
    )
    client = RestContainerLifecycleClient(
        RestApiConfig.from_dict(spec.kwargs["rest_api"]),
        transport=transport,
    )
    rt = RemoteSshRuntime(spec, "sess-live", tmp_path / "session", rest_client=client)

    async def scenario():
        with (
            patch.object(rt, "_wait_for_ssh_ready", new=AsyncMock()) as mock_ready,
            patch.object(rt, "_start_reverse_tunnel", new=AsyncMock()) as mock_tunnel,
            patch.object(rt, "_start_tunnel_watchdog") as mock_watchdog,
            patch.object(
                rt, "_exec_direct", new=AsyncMock(return_value=ExecResult(return_code=0))
            ) as mock_exec,
        ):
            await rt.start()
            assert rt.runtime_id == "ctr-good"
            mock_ready.assert_awaited_once()
            mock_tunnel.assert_awaited_once()
            mock_watchdog.assert_called_once()
            mock_exec.assert_awaited_once()
        await rt.stop()

    asyncio.run(scenario())
    # First failed container was stopped and deleted before recreating ctr-good
    assert ("POST", "/api/v1/containers/ctr-bad/stop") in calls
    assert ("DELETE", "/api/v1/containers/ctr-bad") in calls
    # Second container ran and was cleanly stopped and deleted on rt.stop()
    assert ("GET", "/api/v1/containers/ctr-good/ssh") in calls
    assert ("POST", "/api/v1/containers/ctr-good/stop") in calls
    assert ("DELETE", "/api/v1/containers/ctr-good") in calls


def test_remote_ssh_exec_detached_recovers_from_ssh_disconnect(tmp_path: Path):
    pem = tmp_path / "sandbox.pem"
    pem.write_text("DUMMY PEM", encoding="utf-8")
    transport, _ = _make_mock_transport(
        {"ctr-1": {"start": ["running"], "stop": ["stopped"], "delete": [404]}}
    )
    spec = RuntimeSpec(
        backend="remote_ssh",
        image="ascendc-tilelang:v1",
        workdir="/opt/workspace/agent_workdir",
        kwargs={
            "gateway_url": "http://127.0.0.1:8200",
            "rest_api": {"base_url": "http://mock-api.local"},
            "ssh": {
                "pem_path": str(pem),
                "exec_detached": True,
                "ssh_retry_attempts": 3,
                "ssh_retry_backoff_sec": 0.0,
            },
        },
    )
    client = RestContainerLifecycleClient(
        RestApiConfig.from_dict(spec.kwargs["rest_api"]), transport=transport
    )
    rt = RemoteSshRuntime(spec, "sess-rec", tmp_path / "session", rest_client=client)
    rt._container_id = "ctr-1"
    rt._endpoint = SshEndpoint(host="10.20.30.40", port=2222, user="root")

    wait_responses = iter(
        [
            (255, None, "Connection reset by peer"),
            (0, "0\n", None),
        ]
    )

    async def fake_local_cmd(*args, **kwargs):
        return next(wait_responses)

    async def scenario():
        with (
            patch.object(rt, "_run_ssh_stream", new=AsyncMock(return_value=(0, b"", b""))) as mock_stream,
            patch.object(rt, "_run_local_command", new=AsyncMock(side_effect=fake_local_cmd)),
            patch.object(rt, "_recover_ssh_connection", new=AsyncMock(return_value=rt._endpoint)) as mock_recover,
            patch.object(
                rt, "_fetch_remote_job_output", new=AsyncMock(return_value=("hello\n", None))
            ) as mock_fetch,
        ):
            res = await rt.exec("echo hello")
            assert res.return_code == 0
            assert res.stdout == "hello\n"
            mock_stream.assert_awaited_once()
            mock_recover.assert_awaited_once()
            mock_fetch.assert_awaited_once()

    asyncio.run(scenario())


def test_remote_ssh_stream_retries_on_rc_255_and_watchdog_reconnects(tmp_path: Path):
    pem = tmp_path / "sandbox.pem"
    pem.write_text("DUMMY PEM", encoding="utf-8")
    transport, _ = _make_mock_transport(
        {"ctr-1": {"start": ["running"], "stop": ["stopped"], "delete": [404]}}
    )
    spec = RuntimeSpec(
        backend="remote_ssh",
        image="ascendc-tilelang:v1",
        workdir="/opt/workspace/agent_workdir",
        kwargs={
            "gateway_url": "http://127.0.0.1:8200",
            "rest_api": {"base_url": "http://mock-api.local"},
            "ssh": {
                "pem_path": str(pem),
                "ssh_retry_attempts": 3,
                "ssh_retry_backoff_sec": 0.0,
                "tunnel_reconnect_interval_sec": 0.01,
                "tunnel_reconnect_max_backoff_sec": 0.02,
            },
        },
    )
    client = RestContainerLifecycleClient(
        RestApiConfig.from_dict(spec.kwargs["rest_api"]), transport=transport
    )
    rt = RemoteSshRuntime(spec, "sess-stream", tmp_path / "session", rest_client=client)
    rt._container_id = "ctr-1"
    rt._endpoint = SshEndpoint(host="10.20.30.40", port=2222, user="root")

    stream_calls = iter(
        [
            (255, b"", b"Broken pipe"),
            (0, b"payload", b""),
        ]
    )

    async def fake_stream_once(*args, **kwargs):
        return next(stream_calls)

    async def scenario():
        with (
            patch.object(rt, "_run_ssh_stream_once", new=AsyncMock(side_effect=fake_stream_once)),
            patch.object(rt, "_recover_ssh_connection", new=AsyncMock(return_value=rt._endpoint)) as mock_recover,
        ):
            rc, out, _ = await rt._run_ssh_stream("tar -czf - .", retry_on_disconnect=True)
            assert rc == 0 and out == b"payload"
            mock_recover.assert_awaited_once()

        # Verify watchdog restarts tunnel when the tunnel subprocess exits unexpectedly
        restarted = asyncio.Event()

        class FakeDeadProc:
            returncode = None
            async def wait(self):
                self.returncode = 255
                return 255

        class FakeLiveProc:
            returncode = None
            async def wait(self):
                await asyncio.sleep(60)
                return 0
            def terminate(self):
                self.returncode = 0
            def kill(self):
                self.returncode = -9

        async def fake_start_tunnel(endpoint):
            rt._tunnel_process = FakeLiveProc()
            restarted.set()

        rt._tunnel_process = FakeDeadProc()
        with patch.object(rt, "_start_reverse_tunnel", new=AsyncMock(side_effect=fake_start_tunnel)):
            rt._start_tunnel_watchdog()
            await asyncio.wait_for(restarted.wait(), timeout=2.0)
            assert rt.tunnel_reconnect_count == 1
            rt._destroyed = True
            await rt._stop_reverse_tunnel()

    asyncio.run(scenario())


def test_fast_init_pool_reuse_exclusivity_queue_and_per_container_pem(tmp_path: Path):
    clear_container_pool_registry()
    pem_default = tmp_path / "default.pem"
    pem_a = tmp_path / "a.pem"
    pem_b = tmp_path / "b.pem"
    for p in (pem_default, pem_a, pem_b):
        p.write_text("KEY", encoding="utf-8")

    transport, calls = _make_mock_transport({})
    fast_init_cfg = {
        "enabled": True,
        "pool_name": "test-static-pool",
        "pool_size": 2,
        "acquire_timeout_sec": 5.0,
        "containers": [
            {"container_id": "pre-a", "host": "10.0.1.1", "port": 2201, "user": "root", "pem_path": str(pem_a)},
            {"container_id": "pre-b", "host": "10.0.1.2", "port": 2202, "user": "ubuntu", "pem_path": str(pem_b)},
        ],
    }
    pool = RemoteSshContainerPool(FastInitPoolConfig.from_dict(fast_init_cfg))

    def make_rt(session_id: str) -> RemoteSshRuntime:
        spec = RuntimeSpec(
            backend="remote_ssh",
            image="ascendc-tilelang:v1",
            workdir="/opt/workspace/agent_workdir",
            kwargs={
                "gateway_url": "http://127.0.0.1:8200",
                "rest_api": {"base_url": "http://mock-api.local"},
                "ssh": {"pem_path": str(pem_default)},
                "fast_init": fast_init_cfg,
            },
        )
        client = RestContainerLifecycleClient(
            RestApiConfig.from_dict(spec.kwargs["rest_api"]), transport=transport
        )
        return RemoteSshRuntime(
            spec,
            session_id,
            tmp_path / session_id,
            rest_client=client,
            container_pool=pool,
        )

    killed_whitelists: list[frozenset[int]] = []
    workspace_resets: list[str] = []

    def patch_rt(rt: RemoteSshRuntime):
        rt._wait_for_ssh_ready = AsyncMock()
        rt._probe_ssh_once = AsyncMock(return_value=(True, ""))
        rt._start_reverse_tunnel = AsyncMock()
        rt._start_tunnel_watchdog = lambda: None
        rt._ensure_remote_session_dirs = AsyncMock()
        rt._scan_baseline_pids = AsyncMock(return_value=frozenset({1, 42}))

        async def rec_kill(wl: frozenset[int]):
            killed_whitelists.append(wl)

        async def rec_reset():
            workspace_resets.append(rt.runtime_id)

        rt._kill_non_baseline_processes = AsyncMock(side_effect=rec_kill)
        rt._reset_workspace_only = AsyncMock(side_effect=rec_reset)
        return rt

    async def scenario():
        # Two runtimes (e.g. agent + eval) occupy the 2 distinct slots simultaneously
        rt1 = patch_rt(make_rt("sess-agent"))
        rt2 = patch_rt(make_rt("sess-eval"))
        rt3 = patch_rt(make_rt("sess-queued"))

        await rt1.start()
        await rt2.start()
        assert {rt1.runtime_id, rt2.runtime_id} == {"pre-a", "pre-b"}
        assert str(rt1._validate_pem_file()) == str(pem_a)
        assert str(rt2._validate_pem_file()) == str(pem_b)
        assert pool.leased_count == 2 and pool.idle_count == 0

        # 3rd caller queues until rt1 releases its slot (never shares a container)
        rt3_task = asyncio.create_task(rt3.start())
        await asyncio.sleep(0.05)
        assert not rt3_task.done()
        assert pool.waiter_count == 1

        # Releasing rt1 does NOT call REST stop/delete; it kills non-baseline PIDs, resets workspace, and hands slot to rt3
        await rt1.stop()
        await asyncio.wait_for(rt3_task, timeout=2.0)
        assert rt3.runtime_id == "pre-a"
        assert calls == []  # zero REST calls for healthy pre-created containers
        assert killed_whitelists and all(wl == frozenset({1, 42}) for wl in killed_whitelists)
        assert "pre-a" in workspace_resets

        await rt2.stop()
        await rt3.stop()
        assert pool.leased_count == 0 and pool.idle_count == 2

    asyncio.run(scenario())


def test_fast_init_pool_recreates_unhealthy_container_via_rest(tmp_path: Path):
    clear_container_pool_registry()
    pem = tmp_path / "sandbox.pem"
    pem.write_text("KEY", encoding="utf-8")

    transport, calls = _make_mock_transport(
        {
            "ctr-old": {
                "start": ["running"],
                "stop": ["stopping", "stopped"],
                "delete": ["deleting", 404],
            },
            "ctr-rebuilt": {
                "start": ["pending", "running"],
                "stop": ["stopped"],
                "delete": [404],
            },
        }
    )
    fast_init_cfg = {
        "enabled": True,
        "pool_name": "test-rest-rebuild",
        "pool_size": 1,
        "acquire_timeout_sec": 5.0,
        "recreate_unhealthy_via_rest": True,
    }
    pool = RemoteSshContainerPool(FastInitPoolConfig.from_dict(fast_init_cfg))

    def make_rt(session_id: str) -> RemoteSshRuntime:
        spec = RuntimeSpec(
            backend="remote_ssh",
            image="ascendc-tilelang:v1",
            workdir="/opt/workspace/agent_workdir",
            kwargs={
                "gateway_url": "http://127.0.0.1:8200",
                "rest_api": {
                    "base_url": "http://mock-api.local",
                    "poll_interval_sec": 0.001,
                    "create_retry_backoff_sec": 0.0,
                },
                "ssh": {"pem_path": str(pem)},
                "fast_init": fast_init_cfg,
            },
        )
        client = RestContainerLifecycleClient(
            RestApiConfig.from_dict(spec.kwargs["rest_api"]), transport=transport
        )
        rt = RemoteSshRuntime(
            spec,
            session_id,
            tmp_path / session_id,
            rest_client=client,
            container_pool=pool,
        )
        rt._wait_for_ssh_ready = AsyncMock()
        rt._start_reverse_tunnel = AsyncMock()
        rt._start_tunnel_watchdog = lambda: None
        rt._ensure_remote_session_dirs = AsyncMock()
        rt._scan_baseline_pids = AsyncMock(return_value=frozenset({1, 99}))
        return rt

    async def scenario():
        # First lease creates ctr-old via REST
        rt1 = make_rt("sess-1")
        rt1._probe_ssh_once = AsyncMock(return_value=(True, ""))
        rt1._kill_non_baseline_processes = AsyncMock()
        rt1._reset_workspace_only = AsyncMock()
        await rt1.start()
        assert rt1.runtime_id == "ctr-old"
        await rt1.stop()

        # Second lease finds ctr-old SSH broken -> destroys ctr-old via REST and recreates ctr-rebuilt
        rt2 = make_rt("sess-2")
        rt2._probe_ssh_once = AsyncMock(return_value=(False, "Connection refused"))
        rt2._kill_non_baseline_processes = AsyncMock()
        rt2._reset_workspace_only = AsyncMock()
        await rt2.start()
        assert rt2.runtime_id == "ctr-rebuilt"
        # Next stop succeeds cleanly (no further REST delete)
        rt2._probe_ssh_once = AsyncMock(return_value=(True, ""))
        await rt2.stop()

    asyncio.run(scenario())
    assert ("POST", "/api/v1/containers/ctr-old/stop") in calls
    assert ("DELETE", "/api/v1/containers/ctr-old") in calls
    assert ("GET", "/api/v1/containers/ctr-rebuilt/ssh") in calls
    # ctr-rebuilt stays warm in the pool and is NOT deleted on rt2.stop()
    assert ("DELETE", "/api/v1/containers/ctr-rebuilt") not in calls
