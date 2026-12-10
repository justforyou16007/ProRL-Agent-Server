"""Unit tests for the async RESTful container client and RemoteSshRuntime."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from polar.runtime.factory import create_runtime
from polar.runtime.models import ExecResult, RuntimeSpec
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
            patch.object(rt, "exec", new=AsyncMock(return_value=ExecResult(return_code=0))) as mock_exec,
        ):
            await rt.start()
            assert rt.runtime_id == "ctr-good"
            mock_ready.assert_awaited_once()
            mock_tunnel.assert_awaited_once()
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
