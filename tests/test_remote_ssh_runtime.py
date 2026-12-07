"""Unit tests for the async RESTful container client and RemoteSshRuntime."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from polar.runtime.factory import create_runtime
from polar.runtime.models import ExecResult, RuntimeSpec
from polar.runtime.remote_ssh import RemoteSshRuntime, SshRuntimeConfig
from polar.runtime.rest_client import (
    RestApiConfig,
    RestContainerLifecycleClient,
    SshEndpoint,
)


def _make_mock_transport(status_sequence: list[str]) -> tuple[httpx.MockTransport, list[tuple[str, str]]]:
    calls: list[tuple[str, str]] = []
    poll_idx = {"i": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path))
        if request.method == "POST" and request.url.path == "/api/v1/containers":
            return httpx.Response(200, json={"container_id": "ctr-123"})
        if request.method == "GET" and request.url.path == "/api/v1/containers/ctr-123/status":
            idx = min(poll_idx["i"], len(status_sequence) - 1)
            poll_idx["i"] += 1
            return httpx.Response(200, json={"status": status_sequence[idx]})
        if request.method == "GET" and request.url.path == "/api/v1/containers/ctr-123/ssh":
            return httpx.Response(
                200,
                json={"data": {"ssh": {"host": "10.20.30.40", "port": 2222, "user": "root"}}},
            )
        if request.method == "POST" and request.url.path == "/api/v1/containers/ctr-123/stop":
            return httpx.Response(200, json={"ok": True})
        if request.method == "DELETE" and request.url.path == "/api/v1/containers/ctr-123":
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(404, json={"error": "not found"})

    return httpx.MockTransport(handler), calls


def test_rest_client_async_three_step_lifecycle():
    transport, calls = _make_mock_transport(["pending", "starting", "running"])
    cfg = RestApiConfig(
        base_url="http://mock-container-api.local",
        auth_token="secret-token",
        poll_interval_sec=0.01,
        start_timeout_sec=5.0,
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
        ("GET", "/api/v1/containers/ctr-123/ssh"),
        ("POST", "/api/v1/containers/ctr-123/stop"),
        ("DELETE", "/api/v1/containers/ctr-123"),
    ]


def test_rest_client_wait_fails_on_failed_status():
    transport, _ = _make_mock_transport(["pending", "failed"])
    cfg = RestApiConfig(
        base_url="http://mock-container-api.local",
        poll_interval_sec=0.01,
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


def test_remote_ssh_runtime_start_and_stop_lifecycle(tmp_path: Path):
    pem = tmp_path / "sandbox.pem"
    pem.write_text("DUMMY PEM", encoding="utf-8")
    transport, calls = _make_mock_transport(["starting", "running"])

    spec = RuntimeSpec(
        backend="remote_ssh",
        image="ascendc-tilelang:v1",
        workdir="/opt/workspace/agent_workdir",
        kwargs={
            "gateway_url": "http://127.0.0.1:8200",
            "rest_api": {
                "base_url": "http://mock-api.local",
                "poll_interval_sec": 0.01,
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
            assert rt.runtime_id == "ctr-123"
            mock_ready.assert_awaited_once()
            mock_tunnel.assert_awaited_once()
            mock_exec.assert_awaited_once()
        await rt.stop()

    asyncio.run(scenario())
    assert ("POST", "/api/v1/containers") in calls
    assert ("GET", "/api/v1/containers/ctr-123/ssh") in calls
    assert ("POST", "/api/v1/containers/ctr-123/stop") in calls
    assert ("DELETE", "/api/v1/containers/ctr-123") in calls
