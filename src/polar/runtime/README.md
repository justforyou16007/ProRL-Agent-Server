# Remote SSH + RESTful Lifecycle Runtime (`remote_ssh`)

`polar.runtime` provides a standalone, trainer-agnostic container environment manager that can be installed via `pip install` and reused by any repository.

## Topology

```text
Trainer / vLLM Proxy  <--- Direct HTTP --->  Polar Host (non-training host)
                                                  |
                        RESTful API (async create / stop / delete + status poll)
                        SSH + PEM  (detached exec, tar sync, -R reverse tunnel)
                                                  v
                                        Remote Sandbox Container
```

- **No local Docker daemon required on the Polar host.**
- **Model inference path**: the agent inside the sandbox sends requests to `http://127.0.0.1:<tunnel_remote_port>` → forwarded over SSH `-R` reverse tunnel to Polar Gateway → forwarded directly to the training-side vLLM proxy.
- **Disconnect recovery**:
  - Reverse tunnel runs under a background watchdog that automatically reconnects on drops (refreshing SSH endpoint via REST and exiting fast if the container is dead).
  - `exec()` runs detached inside the container (`nohup setsid`, state under `/polar/session/.exec_jobs/`) so an SSH transport drop (`rc=255`) never kills an in-flight rollout; Polar reconnects and re-attaches to collect the real exit code and stdout/stderr.
  - File transfers (`upload_*` / `download_*`) automatically recover and retry on `rc=255`.

## Two Lifecycle Modes

### 1. Standard Mode (`fast_init.enabled: false`, default)

Every rollout / eval runtime gets a fresh container through the async RESTful API:

1. `POST create_container` → returns `container_id` immediately.
2. Poll `GET status` until `running` (default timeout `900s`, tolerates transient HTTP poll errors).
3. `GET ssh` → returns `(host, port, user)`.
4. If creation/startup/SSH init fails, Polar cleans up the failed container (async stop + delete) and retries up to `create_max_attempts` (default `3`).
5. On `runtime.stop()`, Polar runs async `stop_container` (polls until stopped) followed by async `delete_container` (polls until deleted / 404).

### 2. Fast-Init Reuse Mode (`fast_init.enabled: true`)

Designed for environments where RESTful container creation/deletion takes 5–10 minutes:

- **No per-rollout stop/delete**: containers stay alive in a shared `RemoteSshContainerPool`.
- **Pre-created or REST-filled pool**:
  - Provide `N` pre-created SSH containers in `fast_init.containers` (each may have its own `host`, `port`, `user`, and `pem_path`), **or** leave `containers: []` and set `pool_size: N` to let Polar create up to `N` containers on demand via REST API and reuse them.
- **Strict exclusivity + FIFO queue**:
  - At most **one** task/runtime holds a container at any time (never two tasks in the same container).
  - When eval uses `refresh_runtime=true`, a single session holds two distinct containers (agent + eval), so set `pool_size >= 2`.
  - When all `N` containers are occupied, incoming tasks queue in FIFO order up to `acquire_timeout_sec` (default `7200s` = 2 hours).
- **Process whitelist + workspace-only reset**:
  - When a container first joins the pool in a clean state, Polar scans `/proc` and saves its baseline PIDs as a whitelist (PID 1, `sshd`, platform daemons).
  - On reuse / release, Polar kills every process **not** in the baseline PID whitelist (preserving its own cleanup SSH chain) and clears **only** the workspace directory (`workdir` and `/polar/session`, plus optional `extra_clean_dirs`).
- **Automatic unhealthy container replacement**:
  - If a pooled container becomes unreachable, fails health/reset, or dies according to REST, Polar destroys it via REST API (stop + delete) and creates a fresh replacement container via REST API.

## Using `polar.runtime` Standalone in Other Repositories

Install Polar as a Python package:

```bash
pip install -e /path/to/ProRL-Agent-Server
# or directly from git:
pip install "git+https://github.com/justforyou16007/ProRL-Agent-Server.git@feat/ascendc-rl-t2a-remote-ssh"
```

Minimal usage example:

```python
import asyncio
from pathlib import Path
from polar.runtime import RuntimeSpec, create_runtime

async def main() -> None:
    spec = RuntimeSpec(
        backend="remote_ssh",
        image="ascendc-tilelang:v1",
        workdir="/opt/workspace/agent_workdir",
        kwargs={
            "gateway_url": "http://127.0.0.1:8200",
            "rest_api": {
                "base_url": "http://<CONTAINER_API_HOST>:19000",
                "auth_token": "<TOKEN>",
                "start_timeout_sec": 900.0,
                "stop_timeout_sec": 600.0,
                "delete_timeout_sec": 600.0,
                "create_max_attempts": 3,
            },
            "ssh": {
                "pem_path": "/path/to/default.pem",
                "user": "root",
                "reverse_tunnel_enabled": True,
                "tunnel_remote_port": 18100,
                "exec_detached": True,
            },
            "fast_init": {
                "enabled": True,
                "pool_name": "my-pool",
                "pool_size": 4,
                "acquire_timeout_sec": 7200.0,
                "recreate_unhealthy_via_rest": True,
                "containers": [
                    {
                        "container_id": "pre-01",
                        "host": "10.0.1.11",
                        "port": 2222,
                        "user": "root",
                        "pem_path": "/path/to/key1.pem",
                    },
                ],
            },
        },
    )
    rt = create_runtime(spec, session_id="job-001", session_dir=Path("/tmp/polar_sess"))
    await rt.start()
    try:
        res = await rt.exec("echo hello && pwd")
        print(res.return_code, res.stdout)
    finally:
        await rt.stop()  # fast_init=True -> kill non-baseline PIDs + reset workspace + return to pool

asyncio.run(main())
```

## Adapting the RESTful API Placeholder

All platform-specific REST API URLs, auth headers, request payload builders, and response field extractors live in one file: `src/polar/runtime/rest_client.py` (search for `TODO(rest-api-adapt)`).
