"""``ascendc_sandbox`` trajectory evaluator — SFT/RL aligned verification via TrajEvo's ``ascendc-sandbox``.

Reuses ``ascendc_sandbox.KernelSandbox`` (from ``third_party/trajevo/packages/ascendc-sandbox``)
so RL rollouts running through Polar Gateway share the exact same task layout, source collection,
and clean-container verification pipeline (``tests/test.sh`` -> ``reward.json`` /
``reward-details.json``) as TrajEvo SFT data generation.

Flow:
  1. Collect pure kernel sources from the agent runtime via ``KernelSandbox.collect_artifacts()``
     (or reuse an already-extracted ``sandbox_artifacts_dir`` when ``lazy_refresh_runtime``
     stopped the agent runtime first).
  2. Run ``KernelSandbox.verify()`` inside the fresh evaluator runtime (``fresh_eval_runtime``)
     provided by Polar Gateway (preserving Polar's container lifecycle, ``fast_init`` pool,
     and judge-level retry semantics).
  3. Map ``VerifyResult`` to Polar ``EvalResult``:
     - ``verify.infra_error`` (exit 2, timeout, missing/corrupt ``reward.json``) raises a
       ``RuntimeError("ascendc_sandbox infra failure: ...")`` so Polar retries instead of
       fabricating a 0 reward.
     - Valid task results return ``EvalResult(outcome_reward=score, metadata=...)``.
"""

from __future__ import annotations

import logging
from pathlib import Path
import sys
from typing import Any

from polar.runtime.base import BaseRuntime
from polar.trajectory.evaluator.base import BaseTrajectoryEvaluator
from polar.trajectory.models import EvalResult, Trajectory

logger = logging.getLogger(__name__)


def _ensure_ascendc_sandbox_importable(extra_package_dir: str | None = None) -> None:
    """Import ``ascendc_sandbox``, falling back to ``third_party/trajevo/packages/ascendc-sandbox/src``."""
    try:
        import ascendc_sandbox  # noqa: F401
        return
    except ImportError:
        pass

    candidates: list[Path] = []
    if extra_package_dir:
        base = Path(extra_package_dir).expanduser().resolve()
        candidates.append(base / "src")
        candidates.append(base)
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidates.append(parent / "third_party/trajevo/packages/ascendc-sandbox/src")
        candidates.append(parent / "trajevo/packages/ascendc-sandbox/src")
    for path in candidates:
        if path.is_dir() and str(path) not in sys.path:
            sys.path.insert(0, str(path))
            break


def _resolve_task_dir(
    *,
    task_dir: str | None,
    tasks_root: str | None,
    op_name: str | None,
) -> Path:
    if task_dir and str(task_dir).strip():
        candidate = Path(str(task_dir).strip()).expanduser()
        if candidate.is_dir():
            return candidate.resolve()
        if tasks_root:
            joined = Path(tasks_root).expanduser() / candidate
            if joined.is_dir():
                return joined.resolve()
        raise FileNotFoundError(f"ascendc_sandbox task_dir not found: {task_dir}")
    if tasks_root and op_name:
        joined = Path(tasks_root).expanduser() / str(op_name).strip()
        if joined.is_dir():
            return joined.resolve()
        raise FileNotFoundError(
            f"ascendc_sandbox task directory not found under tasks_root={tasks_root!r} "
            f"for op_name={op_name!r}: {joined}"
        )
    raise ValueError(
        "ascendc_sandbox evaluator requires 'task_dir' or ('tasks_root' and 'op_name')"
    )


async def collect_sandbox_artifacts(
    sandbox: Any, runtime: BaseRuntime, workdir: str, task: Any, dest_dir: Path
) -> Path:
    """Never grade a partial download as an unsuccessful submission."""
    artifacts, _, _, _, collect_error = await sandbox.collect_artifacts(
        runtime, workdir, task, dest_dir
    )
    if collect_error:
        raise RuntimeError(f"ascendc_sandbox infra failure: {collect_error}")
    return artifacts


class AscendcSandboxEvaluator(BaseTrajectoryEvaluator):
    """Trajectory evaluator delegating source collection and verification to ``ascendc_sandbox``."""

    MODE = "ascendc_sandbox"

    def __init__(
        self,
        *,
        task_dir: str | None = None,
        tasks_root: str | None = None,
        op_name: str | None = None,
        workdir: str = "/opt/workspace/agent_workdir",
        sandbox_package_dir: str | None = None,
        reward_mode: str = "score",  # "score" | "binary"
        **_: Any,
    ) -> None:
        self.task_dir = task_dir
        self.tasks_root = tasks_root
        self.op_name = op_name
        self.workdir = workdir or "/opt/workspace/agent_workdir"
        self.sandbox_package_dir = sandbox_package_dir
        self.reward_mode = str(reward_mode or "score").strip().lower()
        if self.reward_mode not in {"score", "binary"}:
            raise ValueError(f"unsupported reward_mode: {reward_mode!r}")

    def _load_sandbox_and_task(self):
        _ensure_ascendc_sandbox_importable(self.sandbox_package_dir)
        from ascendc_sandbox import KernelSandbox, RuntimeConfig, load_task_package

        task_path = _resolve_task_dir(
            task_dir=self.task_dir,
            tasks_root=self.tasks_root,
            op_name=self.op_name,
        )
        task = load_task_package(task_path)
        sandbox = KernelSandbox(RuntimeConfig(workdir=self.workdir))
        return sandbox, task

    async def evaluate(self, trajectory: Trajectory, **runtime: Any) -> EvalResult:
        del trajectory
        source = runtime.get("runtime")
        fresh = runtime.get("fresh_eval_runtime")
        refresh_runtime = bool(runtime.get("refresh_runtime"))
        artifacts_dir = Path(runtime["artifacts_dir"])
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        session_id = str(runtime.get("session_id") or "polar-session")
        env = runtime.get("env") if isinstance(runtime.get("env"), dict) else None

        sandbox, task = self._load_sandbox_and_task()

        # 1. Obtain pure kernel sources (either pre-collected before stopping agent runtime,
        #    or collected directly from the still-live agent runtime).
        collected_dir_raw = runtime.get("sandbox_artifacts_dir")
        if collected_dir_raw:
            collected_artifacts_dir = Path(str(collected_dir_raw))
        else:
            if not isinstance(source, BaseRuntime):
                raise RuntimeError(
                    "ascendc_sandbox infra failure: live agent runtime or pre-collected "
                    "sandbox_artifacts_dir is required"
                )
            collected_artifacts_dir = await collect_sandbox_artifacts(
                sandbox,
                source,
                self.workdir,
                task,
                artifacts_dir / "ascendc_sandbox",
            )

        # 2. Pick judge runtime (prefer fresh clean container when refresh_runtime=true).
        if refresh_runtime and not isinstance(fresh, BaseRuntime):
            raise RuntimeError(
                "ascendc_sandbox infra failure: refresh_runtime=true requires fresh_eval_runtime"
            )
        judge_rt = fresh if isinstance(fresh, BaseRuntime) else source
        if not isinstance(judge_rt, BaseRuntime):
            raise RuntimeError("ascendc_sandbox infra failure: live judge runtime required")

        # 3. Run TrajEvo's exact verifier (`tests/test.sh` -> reward.json / reward-details.json)
        #    inside Polar's judge runtime.
        verify_result = await sandbox.verify(
            task,
            collected_artifacts_dir,
            session_id=session_id,
            work_dir=artifacts_dir / "ascendc_sandbox",
            verifier_env=env,
            existing_runtime=judge_rt,
            existing_workdir=self.workdir,
        )

        # 4. Separate infra failures (raise -> retry) from genuine task scores.
        if verify_result.infra_error or not verify_result.graded:
            raise RuntimeError(
                f"ascendc_sandbox infra failure (rc={verify_result.return_code}): "
                f"{verify_result.reason or 'ungraded verifier output'}"
            )

        reward = float(1.0 if verify_result.passed else 0.0) if self.reward_mode == "binary" else float(verify_result.score)
        return EvalResult(
            outcome_reward=reward,
            metadata={
                "evaluator": self.MODE,
                "task_name": task.name,
                "task_dir": str(task.root),
                "passed": verify_result.passed,
                "score": verify_result.score,
                "rewards": verify_result.rewards,
                "performance": verify_result.performance,
                "details": verify_result.details,
                "reason": verify_result.reason,
                "elapsed_sec": verify_result.elapsed_sec,
            },
        )
