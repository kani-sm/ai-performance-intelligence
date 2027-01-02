#!/usr/bin/env python3
"""Reproducible single-dimension real-GPU optimization experiment runner.

Supports two explicit live execution modes:
- ``concurrent``: User manages two separate live vLLM servers simultaneously (Prompt 05.1).
  Existing safety checks remain unchanged. Never restarts external servers.
- ``sequential``: Runs only ONE managed vLLM server subprocess at a time on a single GPU
  with insufficient VRAM for concurrent instances (Prompt 05.2). Verifies port cleanliness,
  startup health, NVML PID-to-GPU co-location, clean shutdown before starting the next
  server, and partial-run / failure persistence on exceptions.

Strictly enforces AGENTS.md rules:
- NEVER kills unrelated processes or silently reuses an already-running server.
- NEVER fabricates measurements or substitutes synthetic data for missing GPU signals.
- Enforces >= 3 independent repetitions per configuration in counterbalanced/randomized order.
- Never describes sequential results as simultaneous paired trials.
- Records config SHA-256 hashes, launch metadata (secret-free), GPU UUID, collector host ID,
  model/tokenizer revisions, raw outputs, telemetry, and provenance tags.
- Runs the identical deterministic quality dataset against both configurations.
- Persists outcomes strictly through existing AIPI models and Experimentation Engine APIs.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import random
import re
import shlex
import signal
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from uuid import NAMESPACE_URL, uuid4, uuid5

import httpx

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import DEFAULT_DATABASE_URL, resolve_database_url
from app.core.enums import (
    CacheControlPolicy,
    ExecutionMode,
    OptimizationExperimentStatus,
    ProvenanceTag,
    QualityEvaluationStatus,
)
from app.core.security import validate_launch_command_no_secrets
from app.data.database import create_db_engine, get_session_factory
from app.data.models import (
    BenchmarkRun,
    BottleneckFinding,
    HardwareProfile,
    ModelSpec,
    OptimizationExperiment,
    QualityEvaluation,
    Workload,
)
from app.experimentation import (
    DEFAULT_DATASET_ID,
    QualityGateThresholds,
    compute_flag_diff,
    evaluate_outputs,
    finalize_optimization_outcome,
    generate_export_artifact,
    generate_recommendations_for_findings,
    load_quality_dataset,
    verify_applied_config,
)
from app.experimentation.capability_registry import normalize_option_key
from app.experimentation.export_mode import parse_vllm_command_flags
from app.measurement import (
    BenchmarkRunConfig,
    BenchmarkRunner,
    HardwareDiscoveryCollector,
    RequestInvocation,
    RequestObservation,
    TelemetrySampler,
    VLLMAdapter,
    verify_gpu_colocation,
)
from app.measurement.contracts import WorkloadConfig
from sqlalchemy.orm import sessionmaker

DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "traces" / "opt_experiments"
MIN_TRIALS_PER_CONFIG = 3


def make_benchmark_run_id(
    experiment_id: str,
    role: str,
    repetition_index: int,
) -> str:
    """Return a deterministic UUID-sized ID for an experiment trial."""
    key = f"aipi:{experiment_id}:{role.lower()}:{repetition_index}"
    return str(uuid5(NAMESPACE_URL, key))


_REDACT_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"(?i)(--api[-_]?key|--auth[-_]?token)(\s+|=)[^\s'\"]+"),
        r"\1\2[REDACTED]",
    ),
    (
        re.compile(
            r"(?i)\b(HF_TOKEN|HUGGING_FACE_HUB_TOKEN|OPENAI_API_KEY|VLLM_API_KEY|"
            r"AWS_SECRET_ACCESS_KEY|ANTHROPIC_API_KEY|API_KEY|ACCESS_TOKEN)=[^\s'\"]+"
        ),
        r"\1=[REDACTED]",
    ),
    (re.compile(r"(?i)(authorization\s*:\s*bearer\s+)[^\s'\"]+"), r"\1[REDACTED]"),
    (re.compile(r"\bsk-[A-Za-z0-9_\-]{12,}\b"), "[REDACTED_SK_TOKEN]"),
    (re.compile(r"\bhf_[A-Za-z0-9]{12,}\b"), "[REDACTED_HF_TOKEN]"),
)


class ServerLifecycleError(RuntimeError):
    """Raised on managed vLLM startup, health-check, unexpected exit, or shutdown failure."""


def redact_secrets(text: str | None) -> str | None:
    """Redact potential API keys or tokens before logging or persisting error/command text."""
    if text is None:
        return None
    redacted = text
    for pattern, replacement in _REDACT_PATTERNS:
        redacted = pattern.sub(replacement, redacted)
    return redacted


def canonical_config_hash(config: dict[str, Any]) -> str:
    """Return deterministic SHA-256 hex digest of a normalized configuration dict."""
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_randomized_trial_schedule(
    repetitions_per_config: int = MIN_TRIALS_PER_CONFIG,
    *,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Create a deterministic, balanced, randomized baseline/candidate trial order."""
    if repetitions_per_config < MIN_TRIALS_PER_CONFIG:
        raise ValueError(
            f"repetitions_per_config must be >= {MIN_TRIALS_PER_CONFIG} "
            f"(got {repetitions_per_config})"
        )
    entries: list[dict[str, Any]] = []
    for rep_idx in range(repetitions_per_config):
        entries.append({"role": "baseline", "repetition_index": rep_idx})
        entries.append({"role": "candidate", "repetition_index": rep_idx})

    rng = random.Random(seed)
    rng.shuffle(entries)
    for order_idx, item in enumerate(entries):
        item["trial_order"] = order_idx
    return entries


def build_sequential_block_schedule(
    repetitions_per_config: int = MIN_TRIALS_PER_CONFIG,
    *,
    seed: int = 42,
    strategy: str = "counterbalanced",
) -> list[dict[str, Any]]:
    """Create sequential single-server blocks balancing order and thermal drift.

    Strategies:
    - ``counterbalanced``: splits repetitions into two halves per role in an ABBA / BAAB
      pattern (randomized starting role) so neither config runs strictly first or last.
    - ``randomized_interleaved``: one trial per server start, shuffled deterministically.
    - ``single_swap``: one block of all baseline reps and one block of all candidate reps
      in randomized starting order.
    """
    if repetitions_per_config < MIN_TRIALS_PER_CONFIG:
        raise ValueError(
            f"repetitions_per_config must be >= {MIN_TRIALS_PER_CONFIG} "
            f"(got {repetitions_per_config})"
        )

    rng = random.Random(seed)
    first_role, second_role = (
        ("baseline", "candidate") if rng.random() < 0.5 else ("candidate", "baseline")
    )

    if strategy == "randomized_interleaved":
        trials = build_randomized_trial_schedule(repetitions_per_config, seed=seed)
        return [
            {
                "block_index": idx,
                "role": item["role"],
                "repetition_indices": [item["repetition_index"]],
            }
            for idx, item in enumerate(trials)
        ]

    if strategy == "single_swap":
        return [
            {
                "block_index": 0,
                "role": first_role,
                "repetition_indices": list(range(repetitions_per_config)),
            },
            {
                "block_index": 1,
                "role": second_role,
                "repetition_indices": list(range(repetitions_per_config)),
            },
        ]

    if strategy == "counterbalanced":
        split = repetitions_per_config // 2
        if split == 0:
            split = 1
        first_half = list(range(split))
        second_half = list(range(split, repetitions_per_config))
        return [
            {"block_index": 0, "role": first_role, "repetition_indices": first_half},
            {"block_index": 1, "role": second_role, "repetition_indices": first_half},
            {"block_index": 2, "role": second_role, "repetition_indices": second_half},
            {"block_index": 3, "role": first_role, "repetition_indices": second_half},
        ]

    raise ValueError(
        f"Unsupported block strategy {strategy!r}; choose counterbalanced, "
        "randomized_interleaved, or single_swap."
    )


def validate_single_dimension_diff(
    baseline_config: dict[str, Any],
    candidate_config: dict[str, Any],
    *,
    expected_diff_flag: str | None = None,
) -> dict[str, Any]:
    """Compute diff, hashes, and optional strict single-flag verification."""
    diff = compute_flag_diff(baseline_config, candidate_config)
    changed_keys = sorted(
        set(diff["added"].keys())
        | set(diff["removed"].keys())
        | set(diff["changed"].keys())
    )
    matches_expected = True
    if expected_diff_flag is not None:
        expected_norm = normalize_option_key(expected_diff_flag)
        matches_expected = changed_keys == [expected_norm]

    return {
        **diff,
        "changed_keys": changed_keys,
        "expected_diff_flag": (
            normalize_option_key(expected_diff_flag) if expected_diff_flag else None
        ),
        "matches_expected_diff_flag": matches_expected,
        "baseline_config_hash": canonical_config_hash(baseline_config),
        "candidate_config_hash": canonical_config_hash(candidate_config),
    }


def _extract_host_port(url: str) -> tuple[str, int]:
    parsed = urlparse(url)
    host = parsed.hostname or "127.0.0.1"
    if parsed.port is not None:
        return host, parsed.port
    return host, 443 if parsed.scheme == "https" else 80


def _check_server_responding(endpoint_url: str, *, timeout_s: float = 2.0) -> bool:
    """Return True if an HTTP server is already responding on ``/health``."""
    try:
        with httpx.Client(timeout=timeout_s) as client:
            resp = client.get(f"{endpoint_url.rstrip('/')}/health")
            return resp.status_code == 200
    except httpx.HTTPError:
        return False


def _snapshot_env_conditions(collector: HardwareDiscoveryCollector) -> dict[str, Any]:
    """Capture point-in-time GPU environmental metrics without fabricating missing fields."""
    ts = datetime.now(UTC).isoformat()
    try:
        disc = collector.discover(attach_gpu_telemetry=True)
    except Exception as exc:  # noqa: BLE001
        return {
            "timestamp": ts,
            "provenance": ProvenanceTag.UNAVAILABLE.value,
            "error": str(exc),
        }

    values: dict[str, Any] = {
        "timestamp": ts,
        "collector_host_id": disc.collector_host_id,
        "gpu_available": disc.gpu_available,
        "gpu_uuid": disc.profile.gpu_uuid if disc.profile else None,
        "gpu_process_pids": list(disc.gpu_process_pids),
    }
    wanted = {
        "gpu_temperature_c",
        "gpu_power_watts",
        "gpu_sm_utilization_pct",
        "gpu_nvml_memory_controller_utilization_pct",
        "gpu_vram_used_mib",
        "gpu_vram_used_bytes",
        "gpu_vram_total_bytes",
    }
    for sample in disc.samples:
        if sample.metric_name in wanted:
            values[sample.metric_name] = {
                "value": sample.value,
                "unit": sample.unit,
                "provenance": sample.provenance.value,
            }
    return values


def _try_import_psutil() -> Any | None:
    try:
        return importlib.import_module("psutil")
    except ImportError:
        return None


def _is_same_process_identity(
    proc_obj: Any,
    expected_create_time: float | None,
    no_such_exc: type[BaseException],
    access_denied_exc: type[BaseException],
) -> tuple[bool, bool]:
    """Return ``(still_matches_and_alive, access_denied)`` for a captured identity.

    Guards against PID reuse by comparing ``create_time`` when both values are known.
    """
    try:
        if not proc_obj.is_running():
            return False, False
        if expected_create_time is not None:
            actual_ct = proc_obj.create_time()
            if (
                actual_ct is not None
                and abs(float(actual_ct) - float(expected_create_time)) > 1e-3
            ):
                # PID was reused by an unrelated process — treat original as exited.
                return False, False
        return True, False
    except no_such_exc:
        return False, False
    except access_denied_exc:
        return False, True


class ManagedVLLMProcess:
    """Safe single-server subprocess lifecycle manager with process-tree tracking.

    Guarantees:
    - Refuses to launch if another server already answers ``/health`` on the endpoint.
    - Spawns via ``subprocess.Popen(argv, shell=False)`` — never uses a shell.
    - On POSIX, spawns in a dedicated session (``start_new_session=True``) so process-group
      signaling applies strictly to the managed server's own session.
    - Tracks the managed root PID and recursive descendants using optional ``psutil`` with
      ``create_time`` identities where available (guarding against PID reuse).
    - Never kills unrelated processes or signals an unowned process group.
    - Verifies the entire managed process tree has exited before returning from ``stop()``.
    """

    def __init__(
        self,
        *,
        role: str,
        command: str,
        endpoint_url: str,
        startup_timeout_s: float = 300.0,
        poll_interval_s: float = 2.0,
        shutdown_timeout_s: float = 30.0,
        log_path: str | Path | None = None,
        popen_fn: Any = subprocess.Popen,
        health_check_fn: Any = _check_server_responding,
        sleep_fn: Any = time.sleep,
        monotonic_fn: Any = time.monotonic,
        psutil_module: Any = None,
        is_posix: bool | None = None,
        getpgid_fn: Any = None,
        killpg_fn: Any = None,
    ) -> None:
        validate_launch_command_no_secrets(command)
        self.role = role
        self.command = command
        self.endpoint_url = endpoint_url.rstrip("/")
        self.startup_timeout_s = startup_timeout_s
        self.poll_interval_s = poll_interval_s
        self.shutdown_timeout_s = shutdown_timeout_s
        self.log_path = Path(log_path) if log_path is not None else None
        self._log_handle: Any = None
        self._popen_fn = popen_fn
        self._health_check_fn = health_check_fn
        self._sleep_fn = sleep_fn
        self._monotonic_fn = monotonic_fn
        self._psutil = (
            psutil_module if psutil_module is not None else _try_import_psutil()
        )
        self._is_posix = (os.name == "posix") if is_posix is None else is_posix
        self._getpgid_fn = (
            getpgid_fn if getpgid_fn is not None else getattr(os, "getpgid", None)
        )
        self._killpg_fn = (
            killpg_fn if killpg_fn is not None else getattr(os, "killpg", None)
        )
        self._proc: Any = None
        self._session_pgid: int | None = None
        # Maps managed PID -> create_time (float or None) captured while owned by this session.
        self._tracked_identities: dict[int, float | None] = {}
        self.record: dict[str, Any] = {
            "role": role,
            "endpoint_url": self.endpoint_url,
            "command": redact_secrets(command),
            "pid": None,
            "session_pgid": None,
            "tracked_pids": [],
            "descendant_pids": [],
            "force_killed_pids": [],
            "surviving_pids": [],
            "access_denied_pids": [],
            "started_at": None,
            "ready_at": None,
            "startup_duration_s": None,
            "terminated_at": None,
            "return_code": None,
            "termination_method": None,
            "shutdown_verified": False,
            "status": "NOT_STARTED",
            "error": None,
            "log_path": str(self.log_path) if self.log_path else None,
            "startup_log_tail": None,
        }

    def _close_log_handle(self) -> None:
        if self._log_handle is not None:
            try:
                self._log_handle.close()
            finally:
                self._log_handle = None

    def _capture_startup_log_tail(self, max_lines: int = 120) -> None:
        if self.log_path is None or not self.log_path.is_file():
            return
        try:
            lines = self.log_path.read_text(errors="replace").splitlines()
            excerpt = "\n".join(lines[-max_lines:])
            self.record["startup_log_tail"] = redact_secrets(excerpt)
        except OSError as exc:
            self.record["startup_log_tail"] = (
                f"Unable to read startup log: {type(exc).__name__}"
            )

    @property
    def pid(self) -> int | None:
        return int(self._proc.pid) if self._proc is not None else None

    def _psutil_exceptions(self) -> tuple[type[BaseException], type[BaseException]]:
        if self._psutil is None:
            return (LookupError, PermissionError)
        return (self._psutil.NoSuchProcess, self._psutil.AccessDenied)

    def _record_identity(self, pid: int, create_time: float | None) -> None:
        if pid not in self._tracked_identities or (
            self._tracked_identities[pid] is None and create_time is not None
        ):
            self._tracked_identities[pid] = create_time

    def capture_process_tree(self) -> dict[int, float | None]:
        """Recursively capture root and descendant ``(pid -> create_time)`` identities.

        Safe against ``NoSuchProcess``, ``AccessDenied``, PID reuse, and missing ``psutil``.
        Never classifies unrelated processes as managed.
        """
        root_pid = self.pid
        if root_pid is None:
            return {}

        if self._psutil is None:
            self._record_identity(root_pid, None)
            return dict(self._tracked_identities)

        no_such_exc, access_denied_exc = self._psutil_exceptions()
        try:
            root_proc = self._psutil.Process(root_pid)
        except no_such_exc:
            # Root exited; still keep previously captured identities for verification/cleanup.
            return dict(self._tracked_identities)
        except access_denied_exc:
            self._record_identity(root_pid, None)
            if root_pid not in self.record["access_denied_pids"]:
                self.record["access_denied_pids"].append(root_pid)
            return dict(self._tracked_identities)

        try:
            root_ct = float(root_proc.create_time())
        except (no_such_exc, access_denied_exc):
            root_ct = None
        except Exception:  # noqa: BLE001
            root_ct = None

        # Verify we are still looking at our own root if we previously recorded create_time.
        prev_root_ct = self._tracked_identities.get(root_pid)
        if (
            prev_root_ct is not None
            and root_ct is not None
            and abs(root_ct - prev_root_ct) > 1e-3
        ):
            return dict(self._tracked_identities)
        self._record_identity(root_pid, root_ct)

        try:
            children = root_proc.children(recursive=True)
        except no_such_exc:
            return dict(self._tracked_identities)
        except access_denied_exc:
            if root_pid not in self.record["access_denied_pids"]:
                self.record["access_denied_pids"].append(root_pid)
            return dict(self._tracked_identities)

        for child in children:
            try:
                child_pid = int(child.pid)
            except (no_such_exc, access_denied_exc):
                continue

            try:
                child_ct_raw = child.create_time()
                child_ct = float(child_ct_raw) if child_ct_raw is not None else None
            except no_such_exc:
                continue
            except access_denied_exc:
                if child_pid not in self.record["access_denied_pids"]:
                    self.record["access_denied_pids"].append(child_pid)
                continue
            except self._psutil.Error:
                # Ignore expected process-disappearance and access errors.
                continue
            self._record_identity(child_pid, child_ct)

        self._sync_tree_record()
        return dict(self._tracked_identities)

    def _sync_tree_record(self) -> None:
        root_pid = self.pid
        tracked = sorted(self._tracked_identities.keys())
        self.record["tracked_pids"] = tracked
        self.record["descendant_pids"] = [p for p in tracked if p != root_pid]

    def get_managed_pids(self) -> set[int]:
        """Return currently identifiable live PIDs belonging to this managed process tree."""
        identities = self.capture_process_tree()
        if not identities:
            return set()
        if self._psutil is None:
            return {self.pid} if self.is_alive() and self.pid is not None else set()

        no_such_exc, access_denied_exc = self._psutil_exceptions()
        alive_pids: set[int] = set()
        for pid, expected_ct in identities.items():
            if (
                pid == self.pid
                and self._proc is not None
                and self._proc.poll() is not None
            ):
                continue
            try:
                proc_obj = self._psutil.Process(pid)
            except no_such_exc:
                continue
            except access_denied_exc:
                if pid not in self.record["access_denied_pids"]:
                    self.record["access_denied_pids"].append(pid)
                continue
            matches_alive, denied = _is_same_process_identity(
                proc_obj, expected_ct, no_such_exc, access_denied_exc
            )
            if denied and pid not in self.record["access_denied_pids"]:
                self.record["access_denied_pids"].append(pid)
            if matches_alive:
                alive_pids.add(pid)
        return alive_pids

    def _alive_identities(self) -> tuple[list[int], list[int]]:
        """Return ``(alive_pids, access_denied_pids)`` among tracked managed identities."""
        alive: list[int] = []
        denied_pids: list[int] = []
        root_pid = self.pid

        if self._psutil is None:
            if (
                root_pid is not None
                and self._proc is not None
                and self._proc.poll() is None
            ):
                alive.append(root_pid)
            return alive, denied_pids

        # Popen owns the root child process. Its poll() result is authoritative
        # even when psutil cannot inspect the PID (for example, in tests).
        if (
            root_pid is not None
            and self._proc is not None
            and self._proc.poll() is None
        ):
            alive.append(root_pid)

        no_such_exc, access_denied_exc = self._psutil_exceptions()
        for pid, expected_ct in sorted(self._tracked_identities.items()):
            # Root liveness is determined by the owned Popen handle above.
            # psutil identity checks remain mandatory for descendants.
            if pid == root_pid:
                continue
            try:
                proc_obj = self._psutil.Process(pid)
            except no_such_exc:
                continue
            except access_denied_exc:
                denied_pids.append(pid)
                continue
            matches_alive, denied = _is_same_process_identity(
                proc_obj, expected_ct, no_such_exc, access_denied_exc
            )
            if denied:
                denied_pids.append(pid)
            elif matches_alive:
                alive.append(pid)
        return alive, denied_pids

    def _signal_identity(self, pid: int, *, force: bool) -> tuple[bool, bool]:
        """Signal one verified managed process identity. Returns ``(signaled, denied)``."""
        if pid == self.pid and self._proc is not None:
            if self._proc.poll() is not None:
                return False, False
            if force:
                self._proc.kill()
            else:
                self._proc.terminate()
            return True, False

        if self._psutil is None:
            return False, False

        expected_ct = self._tracked_identities.get(pid)
        no_such_exc, access_denied_exc = self._psutil_exceptions()
        try:
            proc_obj = self._psutil.Process(pid)
            matches_alive, denied = _is_same_process_identity(
                proc_obj, expected_ct, no_such_exc, access_denied_exc
            )
            if denied:
                return False, True
            if not matches_alive:
                return False, False
            if force:
                proc_obj.kill()
            else:
                proc_obj.terminate()
            return True, False
        except no_such_exc:
            return False, False
        except access_denied_exc:
            return False, True

    def _try_signal_owned_group(self, *, force: bool) -> bool:
        """Signal process group ONLY when dedicated session ownership is established."""
        if (
            not self._is_posix
            or self._session_pgid is None
            or self._session_pgid != self.pid
            or self._killpg_fn is None
        ):
            return False
        sig = getattr(signal, "SIGKILL" if force else "SIGTERM", None)
        if sig is None:
            return False
        try:
            self._killpg_fn(self._session_pgid, sig)
            return True
        except (ProcessLookupError, PermissionError):
            return False

    def start_and_wait_healthy(self) -> dict[str, Any]:
        """Start the subprocess (dedicated session on POSIX) and wait until healthy."""
        if self._health_check_fn(self.endpoint_url):
            self.record["status"] = "REFUSED_PORT_IN_USE"
            self.record["error"] = (
                f"Existing server already responding at {self.endpoint_url}/health; "
                "refusing to silently reuse a previously running server."
            )
            raise ServerLifecycleError(self.record["error"])

        argv = shlex.split(self.command)
        if not argv:
            raise ServerLifecycleError(f"Empty launch command for {self.role}.")

        t_start = self._monotonic_fn()
        self.record["started_at"] = datetime.now(UTC).isoformat()
        popen_kwargs: dict[str, Any] = {
            "shell": False,
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
        }
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_handle = self.log_path.open("w", encoding="utf-8")
            popen_kwargs["stdout"] = self._log_handle
            popen_kwargs["stderr"] = subprocess.STDOUT
        if self._is_posix:
            popen_kwargs["start_new_session"] = True
        try:
            self._proc = self._popen_fn(argv, **popen_kwargs)
        except Exception as exc:
            self._close_log_handle()
            self.record["status"] = "STARTUP_FAILED"
            self.record["error"] = redact_secrets(f"{type(exc).__name__}: {exc}")
            raise ServerLifecycleError(
                f"Failed to start {self.role} vLLM server: {self.record['error']}"
            ) from exc

        root_pid = int(self._proc.pid)
        self.record["pid"] = root_pid
        self.record["status"] = "STARTING"

        if self._is_posix and self._getpgid_fn is not None:
            try:
                pgid = int(self._getpgid_fn(root_pid))
                if pgid == root_pid:
                    self._session_pgid = pgid
                    self.record["session_pgid"] = pgid
            except (OSError, ProcessLookupError, PermissionError):
                self._session_pgid = None

        self.capture_process_tree()

        deadline = t_start + self.startup_timeout_s
        while self._monotonic_fn() < deadline:
            rc = self._proc.poll()
            if rc is not None:
                self.record["return_code"] = rc
                self.record["status"] = "EXITED_UNEXPECTEDLY"
                self.record["shutdown_verified"] = True
                self.record["terminated_at"] = datetime.now(UTC).isoformat()
                self._capture_startup_log_tail()
                self.record["error"] = (
                    f"{self.role} vLLM server (PID {self.pid}) exited unexpectedly with code {rc} "
                    "during startup."
                )
                raise ServerLifecycleError(self.record["error"])
            if self._health_check_fn(self.endpoint_url):
                now_mono = self._monotonic_fn()
                self.capture_process_tree()
                self.record["ready_at"] = datetime.now(UTC).isoformat()
                self.record["startup_duration_s"] = round(now_mono - t_start, 3)
                self.record["status"] = "HEALTHY"
                return dict(self.record)
            self._sleep_fn(self.poll_interval_s)

        self.record["status"] = "HEALTH_TIMEOUT"
        self.record["error"] = (
            f"{self.role} vLLM server (PID {self.pid}) did not become healthy within "
            f"{self.startup_timeout_s:.1f}s."
        )
        raise ServerLifecycleError(self.record["error"])

    def is_alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def stop(self) -> dict[str, Any]:
        """Terminate the entire managed process tree and verify every identity exited."""
        if self._proc is None:
            self._close_log_handle()
            return dict(self.record)

        # Capture descendants BEFORE terminating root so exiting root cannot orphan them.
        self.capture_process_tree()
        self._sync_tree_record()

        root_rc = self._proc.poll()
        alive_before, denied_before = self._alive_identities()
        if root_rc is not None and not alive_before and not denied_before:
            self.record["return_code"] = root_rc
            self.record["terminated_at"] = self.record["terminated_at"] or (
                datetime.now(UTC).isoformat()
            )
            self.record["termination_method"] = (
                self.record["termination_method"] or "already_exited"
            )
            self.record["surviving_pids"] = []
            self.record["shutdown_verified"] = True
            if self.record["status"] == "HEALTHY":
                self.record["status"] = "STOPPED"
            self._close_log_handle()
            return dict(self.record)

        # Step 1: graceful termination (dedicated PGID on POSIX, otherwise descendants then root).
        denied_set: set[int] = set(self.record.get("access_denied_pids", [])) | set(
            denied_before
        )
        used_pg = self._try_signal_owned_group(force=False)
        if used_pg:
            self.record["termination_method"] = "process_group_terminate"
        else:
            self.record["termination_method"] = "tree_terminate"
            descendants = [p for p in alive_before if p != self.pid]
            for dpid in descendants:
                _, denied = self._signal_identity(dpid, force=False)
                if denied:
                    denied_set.add(dpid)
            if self.pid is not None and self.pid in alive_before:
                _, denied = self._signal_identity(self.pid, force=False)
                if denied:
                    denied_set.add(self.pid)

        deadline = self._monotonic_fn() + self.shutdown_timeout_s
        alive_now, denied_now = self._alive_identities()
        denied_set.update(denied_now)
        while alive_now and self._monotonic_fn() < deadline:
            self._sleep_fn(min(0.5, self.poll_interval_s))
            alive_now, denied_now = self._alive_identities()
            denied_set.update(denied_now)

        # Step 2: escalate any remaining live managed identities to forced kill.
        if alive_now:
            self.record["force_killed_pids"] = sorted(alive_now)
            if self._try_signal_owned_group(force=True):
                self.record["termination_method"] = "process_group_kill"
            else:
                self.record["termination_method"] = "tree_kill"
                for pid in sorted(alive_now, key=lambda p: 1 if p == self.pid else 0):
                    _, denied = self._signal_identity(pid, force=True)
                    if denied:
                        denied_set.add(pid)

            kill_deadline = self._monotonic_fn() + max(
                5.0, self.shutdown_timeout_s / 3.0
            )
            alive_now, denied_now = self._alive_identities()
            denied_set.update(denied_now)
            while alive_now and self._monotonic_fn() < kill_deadline:
                self._sleep_fn(0.25)
                alive_now, denied_now = self._alive_identities()
                denied_set.update(denied_now)

        self.record["return_code"] = self._proc.poll()
        self.record["surviving_pids"] = sorted(alive_now)
        self.record["access_denied_pids"] = sorted(denied_set)
        self._sync_tree_record()

        if alive_now or denied_set:
            self.record["shutdown_verified"] = False
            self.record["status"] = "SHUTDOWN_FAILED"
            detail_parts: list[str] = []
            if alive_now:
                detail_parts.append(f"surviving PIDs {sorted(alive_now)}")
            if denied_set:
                detail_parts.append(
                    f"unverifiable access-denied PIDs {sorted(denied_set)}"
                )
            self.record["error"] = (
                f"Failed to confirm full process-tree termination for managed {self.role} vLLM "
                f"server ({'; '.join(detail_parts)}); refusing to launch next server."
            )
            raise ServerLifecycleError(self.record["error"])

        self.record["terminated_at"] = datetime.now(UTC).isoformat()
        self.record["shutdown_verified"] = True
        if self.record["status"] in {"STARTING", "HEALTHY"}:
            self.record["status"] = "STOPPED"
        self._close_log_handle()
        return dict(self.record)


def build_experiment_plan(
    *,
    finding_id: str,
    baseline_config: dict[str, Any],
    candidate_config_delta: dict[str, Any],
    repetitions_per_config: int = MIN_TRIALS_PER_CONFIG,
    seed: int = 42,
    candidate_port: int = 8001,
    database_url: str | None = None,
    execution_mode: str = "concurrent",
    block_strategy: str = "counterbalanced",
    runtime_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a read-only Export Mode optimization plan without touching the DB or any server."""
    if database_url is not None:
        engine = create_db_engine(database_url)
        session_factory = sessionmaker(
            bind=engine, autoflush=False, autocommit=False, expire_on_commit=False
        )
    else:
        engine = None
        session_factory = get_session_factory()
    try:
        with session_factory() as session:
            finding = session.get(BottleneckFinding, finding_id)
            if finding is None:
                raise ValueError(f"BottleneckFinding not found: {finding_id}")
            baseline_run = session.get(BenchmarkRun, finding.benchmark_id)
            if baseline_run is None:
                raise ValueError(f"BenchmarkRun not found: {finding.benchmark_id}")
            hw = session.get(HardwareProfile, baseline_run.hardware_profile_id)
            ms = session.get(ModelSpec, baseline_run.model_spec_id)

            recs = generate_recommendations_for_findings(
                session, [finding_id], persist=False
            )
            merged_candidate = {**baseline_config, **candidate_config_delta}
            diff_info = validate_single_dimension_diff(
                baseline_config, merged_candidate
            )
            export_artifact = generate_export_artifact(
                baseline_run=baseline_run,
                model_spec=ms,
                hardware=hw,
                baseline_config=baseline_config,
                candidate_config_delta=candidate_config_delta,
                candidate_port=candidate_port,
                runtime_context=runtime_context,
            )
            schedule = (
                build_sequential_block_schedule(
                    repetitions_per_config, seed=seed, strategy=block_strategy
                )
                if execution_mode == "sequential"
                else build_randomized_trial_schedule(repetitions_per_config, seed=seed)
            )

            return {
                "mode": "PLAN_ONLY_NO_GPU_EXECUTED",
                "execution_mode": execution_mode,
                "simultaneous_paired_trials": False
                if execution_mode == "sequential"
                else None,
                "generated_at": datetime.now(UTC).isoformat(),
                "finding_id": finding.id,
                "finding_category": finding.category,
                "finding_status": finding.status,
                "supporting_metric_ids": list(finding.supporting_metric_ids),
                "baseline_run_id": baseline_run.id,
                "historical_benchmark_context": export_artifact[
                    "historical_benchmark_context"
                ],
                "runtime_context": export_artifact["runtime_context"],
                "runtime_validation_status": export_artifact[
                    "runtime_validation_status"
                ],
                "baseline_definition_status": export_artifact[
                    "baseline_definition_status"
                ],
                "baseline_definition_note": export_artifact["baseline_definition_note"],
                "baseline_compatibility": export_artifact["baseline_compatibility"],
                "candidate_compatibility": export_artifact["candidate_compatibility"],
                "hardware_profile": {
                    "id": hw.id if hw else None,
                    "gpu_model": hw.gpu_model if hw else None,
                    "gpu_uuid": hw.gpu_uuid if hw else None,
                    "compute_capability": hw.compute_capability if hw else None,
                },
                "model_spec": {
                    "id": ms.id if ms else None,
                    "model_name": ms.model_name if ms else None,
                    "model_revision": ms.model_revision if ms else None,
                },
                "candidate_recommendations_preview": [
                    {
                        "title": r.title,
                        "status": r.status,
                        "suggested_config_change": r.suggested_config_change_json,
                        "estimated_performance_impact": r.estimated_performance_impact,
                        "blocking_reasons": r.hardware_compatibility_json.get(
                            "blocking_reasons", []
                        ),
                        "compatible_alternatives": r.hardware_compatibility_json.get(
                            "compatible_alternatives", []
                        ),
                    }
                    for r in recs
                ],
                "diff_and_hashes": diff_info,
                "compatibility": export_artifact["candidate_compatibility"],
                "export_artifact": export_artifact,
                "randomized_trial_schedule": schedule,
                "provenance_note": (
                    "No real GPU execution occurred in plan mode. Do not treat plan output as "
                    "measured validation evidence."
                ),
            }
    finally:
        if engine is not None:
            engine.dispose()


def run_quality_probe_against_endpoint(
    *,
    endpoint_url: str,
    model_name: str,
    dataset: dict[str, Any],
    sampling_params: dict[str, Any],
    timeout_seconds: float = 60.0,
) -> tuple[dict[str, str | None], dict[str, str]]:
    """Query a live OpenAI-compatible vLLM endpoint with every dataset item verbatim."""
    url = endpoint_url.rstrip("/") + "/v1/chat/completions"
    outputs: dict[str, str | None] = {}
    errors: dict[str, str] = {}

    with httpx.Client(timeout=timeout_seconds) as client:
        for item in dataset["items"]:
            item_id = item["item_id"]
            body: dict[str, Any] = {
                "model": model_name,
                "messages": [{"role": "user", "content": item["prompt"]}],
                **sampling_params,
            }
            try:
                resp = client.post(url, json=body)
                resp.raise_for_status()
                data = resp.json()
                text = data["choices"][0]["message"]["content"]
                outputs[item_id] = text
            except Exception as exc:  # noqa: BLE001 - capture per-item failure honestly
                outputs[item_id] = None
                errors[item_id] = (
                    redact_secrets(f"{type(exc).__name__}: {exc}") or "error"
                )
    return outputs, errors


def validate_run_mode_safety(args: argparse.Namespace) -> None:
    """Enforce mandatory live-run safety checks for both concurrent and sequential modes."""
    exec_mode = getattr(args, "execution_mode", "concurrent")
    if exec_mode == "concurrent":
        if not args.i_confirm_separate_servers:
            raise ValueError(
                "Live run requires --i-confirm-separate-servers confirming baseline and candidate "
                "run in separate user-managed processes (this script never restarts external "
                "servers)."
            )
        if args.baseline_url.rstrip("/") == args.candidate_url.rstrip("/"):
            raise ValueError(
                "baseline_url and candidate_url must point to separate server endpoints."
            )
        if not args.confirm_colocation:
            raise ValueError(
                "Live run requires --confirm-colocation confirming this collector runs on the same "
                "physical host as the GPU and target vLLM servers."
            )
        validate_launch_command_no_secrets(args.baseline_launch_command)
        validate_launch_command_no_secrets(args.candidate_launch_command)
    elif exec_mode == "sequential":
        validate_launch_command_no_secrets(args.baseline_launch_command)
        validate_launch_command_no_secrets(args.candidate_launch_command)
        if not args.confirm_colocation:
            raise ValueError(
                "Live run requires --confirm-colocation confirming this collector runs on the same "
                "physical host as the GPU and target vLLM server(s)."
            )
        if not getattr(args, "i_confirm_managed_lifecycle", False):
            raise ValueError(
                "Sequential mode requires --i-confirm-managed-lifecycle authorizing this script "
                "to start and stop ONLY its own managed baseline/candidate vLLM subprocesses."
            )
        raw_database_url = getattr(args, "database_url", None)
        if not raw_database_url or not raw_database_url.strip():
            raise ValueError("Sequential mode requires an explicit --database-url.")
        if resolve_database_url(raw_database_url) == DEFAULT_DATABASE_URL:
            raise ValueError(
                "Sequential mode cannot use the application default database; provide an isolated database URL."
            )
        base_cfg = parse_vllm_command_flags(args.baseline_launch_command)
        cand_cfg = parse_vllm_command_flags(args.candidate_launch_command)
        expected_flag = getattr(args, "expected_diff_flag", "max-num-seqs")
        diff_info = validate_single_dimension_diff(
            base_cfg, cand_cfg, expected_diff_flag=expected_flag
        )
        if (
            diff_info["changed_dimensions_count"] != 1
            or not diff_info["matches_expected_diff_flag"]
        ):
            raise ValueError(
                f"Sequential mode requires exactly one changed dimension matching "
                f"'{expected_flag}' (found changed_keys={diff_info['changed_keys']})."
            )
    else:
        raise ValueError(f"Unsupported execution_mode: {exec_mode!r}")


def _make_vllm_executor(
    adapter: VLLMAdapter,
    *,
    benchmark_id: str,
    model_name: str,
    measured_requests: int,
    warmup_requests: int,
    concurrency: int,
    seed: int,
):
    def _exec(inv: RequestInvocation) -> RequestObservation:
        wl_cfg = WorkloadConfig(
            benchmark_id=benchmark_id,
            model_name=model_name,
            prompt_length=inv.prompt_length,
            output_length=inv.output_length,
            request_count=measured_requests,
            warmup_request_count=warmup_requests,
            concurrency=concurrency,
            seed=seed,
            cache_control=CacheControlPolicy.UNIQUE_PREFIXES.value,
            temperature=0.0,
        )
        timing = adapter._execute_single_request(
            wl_cfg, inv.request_index, inv.prompt, inv.is_warmup
        )
        return RequestObservation(
            succeeded=timing.succeeded,
            ttft_ms=timing.ttft_ms,
            tpot_ms=timing.tpot_ms,
            end_to_end_latency_ms=timing.end_to_end_latency_ms,
            input_tokens=timing.input_tokens,
            output_tokens=timing.output_tokens,
            error=redact_secrets(timing.error),
        )

    return _exec


def _execute_concurrent_live_run(args: argparse.Namespace) -> int:
    """Execute concurrent two-server randomized trials (Prompt 05.1 behavior preserved)."""
    validate_run_mode_safety(args)

    baseline_cfg = parse_vllm_command_flags(args.baseline_launch_command)
    candidate_cfg = parse_vllm_command_flags(args.candidate_launch_command)
    diff_info = validate_single_dimension_diff(baseline_cfg, candidate_cfg)
    if not diff_info["single_dimension_change"]:
        print(
            f"WARNING: {diff_info['changed_dimensions_count']} dimensions differ between "
            "baseline and candidate launch commands.",
            file=sys.stderr,
        )

    collector = HardwareDiscoveryCollector()
    hw_discovery = collector.discover(attach_gpu_telemetry=True)
    gpu_uuid = hw_discovery.profile.gpu_uuid if hw_discovery.profile else None
    if not hw_discovery.gpu_available or not gpu_uuid or hw_discovery.profile is None:
        print(
            "ERROR: No physical NVIDIA GPU discovered via NVML on this host. "
            "Refusing to run fake/simulated GPU validation.",
            file=sys.stderr,
        )
        return 2

    coloc_base = verify_gpu_colocation(
        endpoint_url=args.baseline_url,
        explicit_colocation_confirmed=True,
        gpu_uuid=gpu_uuid,
        target_pid=args.baseline_pid,
        gpu_process_pids=hw_discovery.gpu_process_pids,
    )
    coloc_cand = verify_gpu_colocation(
        endpoint_url=args.candidate_url,
        explicit_colocation_confirmed=True,
        gpu_uuid=gpu_uuid,
        target_pid=args.candidate_pid,
        gpu_process_pids=hw_discovery.gpu_process_pids,
    )
    if not coloc_base.attach_gpu_telemetry or not coloc_cand.attach_gpu_telemetry:
        print(
            "ERROR: GPU-to-vLLM co-location could not be verified for both servers. "
            "Check --baseline-pid / --candidate-pid against NVML GPU process list.",
            file=sys.stderr,
        )
        return 2

    experiment_id = (
        f"REAL_GPU_OPT_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}_{uuid4().hex[:6]}"
    )
    out_dir = Path(args.output_dir) / experiment_id
    out_dir.mkdir(parents=True, exist_ok=True)

    schedule = build_randomized_trial_schedule(args.repetitions, seed=args.seed)
    dataset = load_quality_dataset(args.dataset_id)
    sampling_params = {"temperature": 0.0, "max_tokens": 128}

    base_adapter = VLLMAdapter(args.baseline_url)
    cand_adapter = VLLMAdapter(args.candidate_url)
    base_version = base_adapter.fetch_version().version
    cand_version = cand_adapter.fetch_version().version

    session_factory = get_session_factory()
    base_group_id = f"{experiment_id}_BASELINE"
    cand_group_id = f"{experiment_id}_CANDIDATE"
    trial_records: list[dict[str, Any]] = []
    base_run_ids: list[str] = []
    cand_run_ids: list[str] = []

    with session_factory() as session:
        ms = ModelSpec(
            model_name=args.model_name,
            model_revision=args.model_revision,
            tokenizer_revision=args.tokenizer_revision,
            weight_dtype=baseline_cfg.get("dtype"),
            kv_dtype=baseline_cfg.get("kv-cache-dtype"),
        )
        hw = HardwareProfile(**hw_discovery.profile.model_dump())
        wl = Workload(
            workload_name=f"{experiment_id}_workload",
            workload_type="text_generation",
            prompt_length=args.prompt_tokens,
            output_length=args.output_tokens,
            concurrency=args.concurrency,
            seed=args.seed,
            cache_control=CacheControlPolicy.UNIQUE_PREFIXES.value,
        )
        session.add_all([ms, hw, wl])
        session.commit()

        for entry in schedule:
            role = entry["role"]
            rep_idx = entry["repetition_index"]
            is_base = role == "baseline"
            adapter = base_adapter if is_base else cand_adapter
            cmd = (
                args.baseline_launch_command
                if is_base
                else args.candidate_launch_command
            )
            v_str = base_version if is_base else cand_version
            group_id = base_group_id if is_base else cand_group_id
            coloc = coloc_base if is_base else coloc_cand
            run_id = make_benchmark_run_id(experiment_id, role, rep_idx)

            sampler = TelemetrySampler(
                benchmark_id=run_id,
                sampling_interval_s=0.5,
                hardware_collector=collector,
                vllm_adapter=adapter,
                attach_gpu_telemetry=True,
                vllm_version=v_str,
            )
            runner_cfg = BenchmarkRunConfig(
                workload_id=wl.id,
                model_spec_id=ms.id,
                hardware_profile_id=hw.id,
                execution_mode=ExecutionMode.CLOSED_LOOP,
                prompt_length=args.prompt_tokens,
                output_length=args.output_tokens,
                concurrency=args.concurrency,
                request_count=args.measured_requests,
                warmup_request_count=args.warmup_requests,
                seed=args.seed + rep_idx,
                cache_control=CacheControlPolicy.UNIQUE_PREFIXES,
                full_vllm_launch_command=cmd,
                vllm_version=v_str,
                model_revision=args.model_revision,
                tokenizer_revision=args.tokenizer_revision,
                repetition_group_id=group_id,
                repetition_index=rep_idx,
                collector_host_id=coloc.collector_host_id,
                gpu_uuid=coloc.gpu_uuid,
                provenance=ProvenanceTag.MEASURED,
            )
            runner = BenchmarkRunner(
                _make_vllm_executor(
                    adapter,
                    benchmark_id=run_id,
                    model_name=args.model_name,
                    measured_requests=args.measured_requests,
                    warmup_requests=args.warmup_requests,
                    concurrency=args.concurrency,
                    seed=args.seed,
                ),
                db_session=session,
                sampler=sampler,
                source_name="real_gpu_opt_runner",
            )
            result = runner.run(runner_cfg, benchmark_id=run_id)
            run_row = session.get(BenchmarkRun, run_id)
            if run_row is not None:
                run_row.experiment_id = experiment_id
                run_row.configuration_label = role.upper()
                session.commit()

            raw_trial = {
                "trial_order": entry["trial_order"],
                "role": role,
                "repetition_index": rep_idx,
                "run_id": run_id,
                "config_hash": (
                    diff_info["baseline_config_hash"]
                    if is_base
                    else diff_info["candidate_config_hash"]
                ),
                "status": result.status.value,
                "summary": result.model_dump(mode="json"),
            }
            (out_dir / f"{run_id}.json").write_text(
                json.dumps(raw_trial, indent=2), encoding="utf-8"
            )
            trial_records.append(raw_trial)
            if is_base:
                base_run_ids.append(run_id)
            else:
                cand_run_ids.append(run_id)

        base_outputs, base_errors = run_quality_probe_against_endpoint(
            endpoint_url=args.baseline_url,
            model_name=args.model_name,
            dataset=dataset,
            sampling_params=sampling_params,
        )
        cand_outputs, cand_errors = run_quality_probe_against_endpoint(
            endpoint_url=args.candidate_url,
            model_name=args.model_name,
            dataset=dataset,
            sampling_params=sampling_params,
        )
        base_scored = evaluate_outputs(
            dataset=dataset,
            outputs_by_item_id=base_outputs,
            errors_by_item_id=base_errors,
        )
        cand_scored = evaluate_outputs(
            dataset=dataset,
            outputs_by_item_id=cand_outputs,
            errors_by_item_id=cand_errors,
        )
        (out_dir / "quality_baseline_raw.json").write_text(
            json.dumps(
                {"outputs": base_outputs, "errors": base_errors, "scored": base_scored},
                indent=2,
            ),
            encoding="utf-8",
        )
        (out_dir / "quality_candidate_raw.json").write_text(
            json.dumps(
                {"outputs": cand_outputs, "errors": cand_errors, "scored": cand_scored},
                indent=2,
            ),
            encoding="utf-8",
        )

        verification = verify_applied_config(
            candidate_cfg, observed_launch_command=args.candidate_launch_command
        )
        exp_row = OptimizationExperiment(
            name=experiment_id,
            baseline_run_id=base_run_ids[0],
            candidate_run_id=cand_run_ids[0],
            baseline_repetition_group_id=base_group_id,
            candidate_repetition_group_id=cand_group_id,
            workload_id=wl.id,
            model_spec_id=ms.id,
            hardware_profile_id=hw.id,
            baseline_config_json=baseline_cfg,
            proposed_candidate_config_json=candidate_cfg,
            actual_applied_config_json=candidate_cfg,
            flag_diff_json=diff_info,
            config_verification_status=verification["verification_status"],
            config_verification_details_json=verification,
            changed_dimensions_count=diff_info["changed_dimensions_count"],
            status=OptimizationExperimentStatus.CANDIDATE_ATTACHED.value,
        )
        session.add(exp_row)
        session.flush()

        base_q_row = QualityEvaluation(
            experiment_id=exp_row.id,
            benchmark_run_id=base_run_ids[0],
            role="baseline",
            dataset_id=dataset["dataset_id"],
            dataset_version=dataset["version"],
            prompt_template_id=dataset["prompt_template_id"],
            sampling_params_json=sampling_params,
            model_revision=args.model_revision,
            sample_count=base_scored["sample_count"],
            metrics_json=base_scored["metrics"],
            item_results_json=base_scored["item_results"],
            provenance=ProvenanceTag.MEASURED.value,
            status=QualityEvaluationStatus.COMPLETED.value,
        )
        cand_q_row = QualityEvaluation(
            experiment_id=exp_row.id,
            benchmark_run_id=cand_run_ids[0],
            role="candidate",
            dataset_id=dataset["dataset_id"],
            dataset_version=dataset["version"],
            prompt_template_id=dataset["prompt_template_id"],
            sampling_params_json=sampling_params,
            model_revision=args.model_revision,
            quantization_method=candidate_cfg.get("quantization"),
            sample_count=cand_scored["sample_count"],
            metrics_json=cand_scored["metrics"],
            item_results_json=cand_scored["item_results"],
            provenance=ProvenanceTag.MEASURED.value,
            status=QualityEvaluationStatus.COMPLETED.value,
        )
        session.add_all([base_q_row, cand_q_row])
        session.flush()

        outcome = finalize_optimization_outcome(
            session,
            exp_row,
            baseline_quality_eval=base_q_row,
            candidate_quality_eval=cand_q_row,
            thresholds=QualityGateThresholds(),
        )
        summary = {
            "execution_mode": "concurrent",
            "experiment_id": exp_row.id,
            "outcome_id": outcome.id,
            "final_decision": outcome.final_decision,
            "quality_status": outcome.quality_status,
            "diff_and_hashes": diff_info,
            "trials": trial_records,
        }
        (out_dir / "summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        print(json.dumps(summary, indent=2))
    return 0


def execute_sequential_experiment(
    *,
    baseline_launch_command: str,
    candidate_launch_command: str,
    baseline_url: str,
    candidate_url: str,
    model_name: str,
    model_revision: str | None = None,
    tokenizer_revision: str | None = None,
    prompt_tokens: int = 512,
    output_tokens: int = 256,
    concurrency: int = 32,
    warmup_requests: int = 5,
    measured_requests: int = 40,
    repetitions: int = MIN_TRIALS_PER_CONFIG,
    seed: int = 42,
    block_strategy: str = "counterbalanced",
    expected_diff_flag: str = "max-num-seqs",
    dataset_id: str = DEFAULT_DATASET_ID,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    startup_timeout_s: float = 300.0,
    shutdown_timeout_s: float = 30.0,
    confirm_colocation: bool = True,
    database_url: str | None = None,
    process_factory: Any = None,
    collector_factory: Any = None,
    adapter_factory: Any = None,
    runner_factory: Any = None,
    quality_probe_fn: Any = None,
) -> dict[str, Any]:
    """Execute a sequential single-GPU optimization experiment (1 server active at a time).

    Injecting factories enables full CPU-only unit testing of every lifecycle and failure
    branch without a physical GPU or real vLLM subprocesses.
    """
    baseline_url = baseline_url.rstrip("/")
    candidate_url = candidate_url.rstrip("/")
    if not baseline_url or not candidate_url:
        raise ValueError("Baseline and candidate endpoints are required.")
    if baseline_url == candidate_url:
        raise ValueError("Baseline and candidate endpoints must be distinct.")
    validate_launch_command_no_secrets(baseline_launch_command)
    validate_launch_command_no_secrets(candidate_launch_command)
    if not confirm_colocation:
        raise ValueError(
            "Sequential mode requires explicit co-location confirmation on the GPU host."
        )

    baseline_cfg = parse_vllm_command_flags(baseline_launch_command)
    candidate_cfg = parse_vllm_command_flags(candidate_launch_command)
    diff_info = validate_single_dimension_diff(
        baseline_cfg, candidate_cfg, expected_diff_flag=expected_diff_flag
    )
    if (
        diff_info["changed_dimensions_count"] != 1
        or not diff_info["matches_expected_diff_flag"]
    ):
        raise ValueError(
            f"Sequential mode requires exactly one changed dimension matching "
            f"'{expected_diff_flag}' (changed_keys={diff_info['changed_keys']})."
        )

    if database_url is None or not database_url.strip():
        raise ValueError(
            "Sequential experiments require an explicit isolated database_url."
        )
    if resolve_database_url(database_url) == DEFAULT_DATABASE_URL:
        raise ValueError(
            "Sequential experiments cannot use the application default database."
        )

    blocks = build_sequential_block_schedule(
        repetitions, seed=seed, strategy=block_strategy
    )
    dataset = load_quality_dataset(dataset_id)
    sampling_params = {"temperature": 0.0, "max_tokens": 128}

    experiment_id = (
        f"REAL_GPU_SEQ_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}_{uuid4().hex[:6]}"
    )
    out_dir = Path(output_dir) / experiment_id
    out_dir.mkdir(parents=True, exist_ok=True)

    collector = (
        collector_factory() if collector_factory else HardwareDiscoveryCollector()
    )
    probe_fn = quality_probe_fn or run_quality_probe_against_endpoint
    make_proc = process_factory or (
        lambda role, cmd: ManagedVLLMProcess(
            role=role,
            command=cmd,
            endpoint_url=baseline_url if role == "baseline" else candidate_url,
            startup_timeout_s=startup_timeout_s,
            shutdown_timeout_s=shutdown_timeout_s,
            log_path=out_dir / f"{role}_vllm.log",
        )
    )
    make_adapter = adapter_factory or (lambda url: VLLMAdapter(url))

    pre_disc = collector.discover(attach_gpu_telemetry=True)
    gpu_uuid = pre_disc.profile.gpu_uuid if pre_disc.profile else None
    if not pre_disc.gpu_available or not gpu_uuid or pre_disc.profile is None:
        raise ServerLifecycleError(
            "No physical NVIDIA GPU discovered via NVML on this host; "
            "refusing to run fake/simulated sequential GPU validation."
        )

    if database_url is not None:
        engine = create_db_engine(database_url)
        session_factory = sessionmaker(
            bind=engine, autoflush=False, autocommit=False, expire_on_commit=False
        )
    else:
        engine = None
        session_factory = get_session_factory()

    base_group_id = f"{experiment_id}_BASELINE"
    cand_group_id = f"{experiment_id}_CANDIDATE"
    lifecycle_records: list[dict[str, Any]] = []
    trial_records: list[dict[str, Any]] = []
    base_run_ids: list[str] = []
    cand_run_ids: list[str] = []
    quality_eval_ids: dict[str, str] = {}
    quality_raw: dict[str, dict[str, Any]] = {}
    quality_failed: dict[str, str] = {}
    server_versions: dict[str, str | None] = {}
    trial_order = 0
    failure_reason: str | None = None
    failure_stage: str | None = None
    active_proc: Any = None
    max_simultaneous_servers = 0
    current_active = 0

    try:
        with session_factory() as session:
            ms = ModelSpec(
                model_name=model_name,
                model_revision=model_revision,
                tokenizer_revision=tokenizer_revision,
                weight_dtype=baseline_cfg.get("dtype"),
                kv_dtype=baseline_cfg.get("kv-cache-dtype"),
            )
            hw = HardwareProfile(**pre_disc.profile.model_dump())
            wl = Workload(
                workload_name=f"{experiment_id}_workload",
                workload_type="text_generation",
                prompt_length=prompt_tokens,
                output_length=output_tokens,
                concurrency=concurrency,
                seed=seed,
                cache_control=CacheControlPolicy.UNIQUE_PREFIXES.value,
            )
            session.add_all([ms, hw, wl])
            session.commit()

            try:
                for block in blocks:
                    role = block["role"]
                    active_endpoint_url = (
                        baseline_url if role == "baseline" else candidate_url
                    )
                    is_base = role == "baseline"
                    cmd = (
                        baseline_launch_command if is_base else candidate_launch_command
                    )
                    group_id = base_group_id if is_base else cand_group_id
                    cfg_hash = (
                        diff_info["baseline_config_hash"]
                        if is_base
                        else diff_info["candidate_config_hash"]
                    )
                    pre_env = _snapshot_env_conditions(collector)
                    proc = make_proc(role, cmd)
                    active_proc = proc
                    adapter: Any = None
                    block_error: Exception | None = None

                    try:
                        failure_stage = f"block_{block['block_index']}_{role}_startup"
                        proc.start_and_wait_healthy()
                        current_active += 1
                        max_simultaneous_servers = max(
                            max_simultaneous_servers, current_active
                        )

                        # Verify NVML PID-to-GPU association against the managed process tree.
                        failure_stage = (
                            f"block_{block['block_index']}_{role}_colocation"
                        )
                        live_disc = collector.discover(attach_gpu_telemetry=True)
                        managed_pids = (
                            proc.get_managed_pids()
                            if hasattr(proc, "get_managed_pids")
                            else ({proc.pid} if proc.pid is not None else set())
                        )
                        nvml_gpu_pids = list(live_disc.gpu_process_pids)
                        matched_gpu_pids = sorted(managed_pids & set(nvml_gpu_pids))
                        verified_target_pid = (
                            matched_gpu_pids[0] if matched_gpu_pids else None
                        )
                        coloc = verify_gpu_colocation(
                            endpoint_url=active_endpoint_url,
                            explicit_colocation_confirmed=True,
                            gpu_uuid=(
                                live_disc.profile.gpu_uuid
                                if live_disc.profile
                                else gpu_uuid
                            ),
                            target_pid=verified_target_pid,
                            gpu_process_pids=nvml_gpu_pids,
                            allowed_target_pids=managed_pids,
                        )
                        if (
                            not coloc.attach_gpu_telemetry
                            or verified_target_pid is None
                        ):
                            raise ServerLifecycleError(
                                f"GPU-to-vLLM co-location failed for {role}: no managed PID "
                                f"({sorted(managed_pids)}) found in NVML GPU PIDs "
                                f"({nvml_gpu_pids})."
                            )

                        adapter = make_adapter(active_endpoint_url)
                        ver_info = adapter.fetch_version()
                        server_versions[role] = ver_info.version

                        for rep_idx in block["repetition_indices"]:
                            failure_stage = (
                                f"block_{block['block_index']}_{role}_r{rep_idx}"
                            )
                            run_id = make_benchmark_run_id(experiment_id, role, rep_idx)
                            sampler = TelemetrySampler(
                                benchmark_id=run_id,
                                sampling_interval_s=0.5,
                                hardware_collector=collector,
                                vllm_adapter=adapter,
                                attach_gpu_telemetry=True,
                                vllm_version=ver_info.version,
                            )
                            runner_cfg = BenchmarkRunConfig(
                                workload_id=wl.id,
                                model_spec_id=ms.id,
                                hardware_profile_id=hw.id,
                                execution_mode=ExecutionMode.CLOSED_LOOP,
                                prompt_length=prompt_tokens,
                                output_length=output_tokens,
                                concurrency=concurrency,
                                request_count=measured_requests,
                                warmup_request_count=warmup_requests,
                                seed=seed + rep_idx,
                                cache_control=CacheControlPolicy.UNIQUE_PREFIXES,
                                full_vllm_launch_command=cmd,
                                vllm_version=ver_info.version,
                                model_revision=model_revision,
                                tokenizer_revision=tokenizer_revision,
                                repetition_group_id=group_id,
                                repetition_index=rep_idx,
                                collector_host_id=coloc.collector_host_id,
                                gpu_uuid=coloc.gpu_uuid,
                                environment_snapshot_json={
                                    "execution_mode": "sequential",
                                    "simultaneous_paired_trials": False,
                                    "block_index": block["block_index"],
                                    "trial_order": trial_order,
                                    "pre_block_env": pre_env,
                                    "server_pid": proc.pid,
                                    "managed_pids": sorted(managed_pids),
                                    "nvml_gpu_pids": nvml_gpu_pids,
                                    "matched_gpu_pids": matched_gpu_pids,
                                    "verified_gpu_pid": verified_target_pid,
                                    "colocation_status": coloc.association_status,
                                },
                                provenance=ProvenanceTag.MEASURED,
                            )
                            if runner_factory is not None:
                                runner = runner_factory(
                                    adapter, session, sampler, run_id
                                )
                            else:
                                runner = BenchmarkRunner(
                                    _make_vllm_executor(
                                        adapter,
                                        benchmark_id=run_id,
                                        model_name=model_name,
                                        measured_requests=measured_requests,
                                        warmup_requests=warmup_requests,
                                        concurrency=concurrency,
                                        seed=seed,
                                    ),
                                    db_session=session,
                                    sampler=sampler,
                                    source_name="real_gpu_opt_runner_sequential",
                                )
                            result = runner.run(runner_cfg, benchmark_id=run_id)
                            run_row = session.get(BenchmarkRun, run_id)
                            if run_row is not None:
                                run_row.experiment_id = experiment_id
                                run_row.configuration_label = role.upper()
                                session.commit()

                            raw_trial = {
                                "execution_mode": "sequential",
                                "simultaneous_paired_trials": False,
                                "block_index": block["block_index"],
                                "trial_order": trial_order,
                                "role": role,
                                "repetition_index": rep_idx,
                                "run_id": run_id,
                                "server_pid": proc.pid,
                                "config_hash": cfg_hash,
                                "status": result.status.value,
                                "summary": result.model_dump(mode="json"),
                            }
                            (out_dir / f"{run_id}.json").write_text(
                                json.dumps(raw_trial, indent=2), encoding="utf-8"
                            )
                            trial_records.append(raw_trial)
                            if is_base:
                                base_run_ids.append(run_id)
                            else:
                                cand_run_ids.append(run_id)
                            trial_order += 1

                        # Run identical quality probe once per role while that server is active.
                        if role not in quality_raw and role not in quality_failed:
                            failure_stage = (
                                f"block_{block['block_index']}_{role}_quality"
                            )
                            try:
                                q_outputs, q_errors = probe_fn(
                                    endpoint_url=active_endpoint_url,
                                    model_name=model_name,
                                    dataset=dataset,
                                    sampling_params=sampling_params,
                                )
                                q_scored = evaluate_outputs(
                                    dataset=dataset,
                                    outputs_by_item_id=q_outputs,
                                    errors_by_item_id=q_errors,
                                )
                                quality_raw[role] = {
                                    "outputs": q_outputs,
                                    "errors": q_errors,
                                    "scored": q_scored,
                                }
                                (out_dir / f"quality_{role}_raw.json").write_text(
                                    json.dumps(quality_raw[role], indent=2),
                                    encoding="utf-8",
                                )
                            except Exception as exc:  # noqa: BLE001
                                quality_failed[role] = (
                                    redact_secrets(f"{type(exc).__name__}: {exc}")
                                    or "error"
                                )
                    except Exception as exc:
                        block_error = exc
                        raise
                    finally:
                        post_env = _snapshot_env_conditions(collector)
                        if hasattr(adapter, "close"):
                            adapter.close()
                        stop_rec = proc.stop()
                        if current_active > 0 and stop_rec.get("shutdown_verified"):
                            current_active -= 1
                        active_proc = None
                        stop_rec["block_index"] = block["block_index"]
                        stop_rec["pre_block_env"] = pre_env
                        stop_rec["post_block_env"] = post_env
                        lifecycle_records.append(stop_rec)
                        if block_error is None and not stop_rec.get(
                            "shutdown_verified"
                        ):
                            raise ServerLifecycleError(
                                f"Shutdown not verified after block {block['block_index']} ({role})"
                            )

                if quality_failed:
                    failure_stage = "quality_evaluation"
                    failure_reason = f"Quality evaluation failed: {quality_failed}"
            except Exception as exc:  # noqa: BLE001 -- persist all experiment failures
                failure_reason = (
                    redact_secrets(f"{type(exc).__name__}: {exc}") or "error"
                )
            finally:
                if active_proc is not None:
                    try:
                        stop_rec = active_proc.stop()
                        lifecycle_records.append(stop_rec)
                    except Exception as stop_exc:  # noqa: BLE001
                        failure_reason = (
                            f"{failure_reason or ''} | orphan_stop_error: "
                            f"{redact_secrets(str(stop_exc))}"
                        ).strip(" |")

            # Persist experiment & outcome honestly (including partial/failed experiments).
            first_base = base_run_ids[0] if base_run_ids else None
            first_cand = cand_run_ids[0] if cand_run_ids else None
            placeholder_base_id = first_base
            if placeholder_base_id is None:
                placeholder_base_id = f"{experiment_id}_ABORTED_BASELINE"
                session.add(
                    BenchmarkRun(
                        id=placeholder_base_id,
                        workload_id=wl.id,
                        model_spec_id=ms.id,
                        hardware_profile_id=hw.id,
                        status="FAILED",
                        full_vllm_launch_command=baseline_launch_command,
                        experiment_id=experiment_id,
                        configuration_label="BASELINE",
                        repetition_group_id=base_group_id,
                        repetition_index=0,
                        model_revision=model_revision,
                        tokenizer_revision=tokenizer_revision,
                        gpu_uuid=gpu_uuid,
                        collector_host_id=pre_disc.collector_host_id,
                        environment_snapshot_json={
                            "execution_mode": "sequential",
                            "aborted_before_measurement": True,
                            "failure_stage": failure_stage,
                            "failure_reason": failure_reason,
                        },
                    )
                )
                session.commit()

            verification = verify_applied_config(
                candidate_cfg, observed_launch_command=candidate_launch_command
            )
            exp_status = (
                OptimizationExperimentStatus.FAILED.value
                if failure_reason is not None
                else OptimizationExperimentStatus.CANDIDATE_ATTACHED.value
            )
            exp_row = OptimizationExperiment(
                name=experiment_id,
                baseline_run_id=placeholder_base_id,
                candidate_run_id=first_cand,
                baseline_repetition_group_id=base_group_id,
                candidate_repetition_group_id=cand_group_id if cand_run_ids else None,
                workload_id=wl.id,
                model_spec_id=ms.id,
                hardware_profile_id=hw.id,
                baseline_config_json=baseline_cfg,
                proposed_candidate_config_json=candidate_cfg,
                actual_applied_config_json=candidate_cfg if first_cand else None,
                flag_diff_json=diff_info,
                config_verification_status=verification["verification_status"],
                config_verification_details_json=verification,
                changed_dimensions_count=diff_info["changed_dimensions_count"],
                status=exp_status,
                failure_reason=failure_reason,
            )
            session.add(exp_row)
            session.flush()

            base_q_row: QualityEvaluation | None = None
            cand_q_row: QualityEvaluation | None = None
            for role, q_data in quality_raw.items():
                target_run = first_base if role == "baseline" else first_cand
                q_row = QualityEvaluation(
                    experiment_id=exp_row.id,
                    benchmark_run_id=target_run,
                    role=role,
                    dataset_id=dataset["dataset_id"],
                    dataset_version=dataset["version"],
                    prompt_template_id=dataset["prompt_template_id"],
                    sampling_params_json=sampling_params,
                    model_revision=model_revision,
                    quantization_method=candidate_cfg.get("quantization")
                    if role == "candidate"
                    else None,
                    sample_count=q_data["scored"]["sample_count"],
                    metrics_json=q_data["scored"]["metrics"],
                    item_results_json=q_data["scored"]["item_results"],
                    provenance=ProvenanceTag.MEASURED.value,
                    status=QualityEvaluationStatus.COMPLETED.value,
                )
                session.add(q_row)
                session.flush()
                quality_eval_ids[role] = q_row.id
                if role == "baseline":
                    base_q_row = q_row
                else:
                    cand_q_row = q_row

            outcome = finalize_optimization_outcome(
                session,
                exp_row,
                baseline_quality_eval=base_q_row,
                candidate_quality_eval=cand_q_row,
                thresholds=QualityGateThresholds(),
            )
            summary = {
                "execution_mode": "sequential",
                "simultaneous_paired_trials": False,
                "max_simultaneous_servers": max_simultaneous_servers,
                "experiment_id": exp_row.id,
                "experiment_name": experiment_id,
                "outcome_id": outcome.id,
                "status": "FAILED" if failure_reason is not None else "COMPLETED",
                "final_decision": outcome.final_decision,
                "quality_status": outcome.quality_status,
                "failure_stage": failure_stage,
                "failure_reason": failure_reason,
                "server_versions": server_versions,
                "diff_and_hashes": diff_info,
                "lifecycle_records": lifecycle_records,
                "quality_eval_ids": quality_eval_ids,
                "quality_failed": quality_failed,
                "trials": trial_records,
                "output_dir": str(out_dir),
            }
            (out_dir / "summary.json").write_text(
                json.dumps(summary, indent=2), encoding="utf-8"
            )
            return summary
    finally:
        if engine is not None:
            engine.dispose()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)

    plan_p = sub.add_parser(
        "plan", help="Generate CPU-safe Export Mode plan (no GPU execution)."
    )
    plan_p.add_argument("--finding-id", required=True)
    plan_p.add_argument("--baseline-config-json", default="{}")
    plan_p.add_argument("--candidate-delta-json", required=True)
    plan_p.add_argument("--repetitions", type=int, default=MIN_TRIALS_PER_CONFIG)
    plan_p.add_argument("--seed", type=int, default=42)
    plan_p.add_argument("--candidate-port", type=int, default=8001)
    plan_p.add_argument(
        "--execution-mode", choices=("concurrent", "sequential"), default="concurrent"
    )
    plan_p.add_argument(
        "--block-strategy",
        choices=("counterbalanced", "randomized_interleaved", "single_swap"),
        default="counterbalanced",
    )
    plan_p.add_argument(
        "--runtime-context-json",
        default=None,
        help="Optional JSON describing actual runtime vLLM/GPU/model metadata.",
    )
    plan_p.add_argument("--output", default=None)

    run_p = sub.add_parser(
        "run",
        help="Execute real-GPU optimization experiment in concurrent or sequential mode.",
    )
    run_p.add_argument(
        "--execution-mode",
        choices=("concurrent", "sequential"),
        default="concurrent",
        help="concurrent (default, 2 user-managed servers) or sequential (1 managed server).",
    )
    run_p.add_argument("--baseline-url", required=True)
    run_p.add_argument("--candidate-url", default=None)
    run_p.add_argument("--baseline-launch-command", required=True)
    run_p.add_argument("--candidate-launch-command", required=True)
    run_p.add_argument("--baseline-pid", type=int, default=None)
    run_p.add_argument("--candidate-pid", type=int, default=None)
    run_p.add_argument("--model-name", required=True)
    run_p.add_argument("--model-revision", default=None)
    run_p.add_argument("--tokenizer-revision", default=None)
    run_p.add_argument("--prompt-tokens", type=int, default=512)
    run_p.add_argument("--output-tokens", type=int, default=256)
    run_p.add_argument("--concurrency", type=int, default=32)
    run_p.add_argument("--warmup-requests", type=int, default=5)
    run_p.add_argument("--measured-requests", type=int, default=40)
    run_p.add_argument("--repetitions", type=int, default=MIN_TRIALS_PER_CONFIG)
    run_p.add_argument("--seed", type=int, default=42)
    run_p.add_argument(
        "--block-strategy",
        choices=("counterbalanced", "randomized_interleaved", "single_swap"),
        default="counterbalanced",
    )
    run_p.add_argument("--expected-diff-flag", default="max-num-seqs")
    run_p.add_argument("--startup-timeout-s", type=float, default=300.0)
    run_p.add_argument("--shutdown-timeout-s", type=float, default=30.0)
    run_p.add_argument("--dataset-id", default=DEFAULT_DATASET_ID)
    run_p.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    run_p.add_argument(
        "--database-url",
        default=None,
        help="Required isolated database URL for sequential runs.",
    )
    run_p.add_argument("--confirm-colocation", action="store_true")
    run_p.add_argument("--i-confirm-separate-servers", action="store_true")
    run_p.add_argument("--i-confirm-managed-lifecycle", action="store_true")

    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.mode == "plan":
        plan = build_experiment_plan(
            finding_id=args.finding_id,
            baseline_config=json.loads(args.baseline_config_json),
            candidate_config_delta=json.loads(args.candidate_delta_json),
            repetitions_per_config=args.repetitions,
            seed=args.seed,
            candidate_port=args.candidate_port,
            execution_mode=args.execution_mode,
            block_strategy=args.block_strategy,
            runtime_context=(
                json.loads(args.runtime_context_json)
                if args.runtime_context_json
                else None
            ),
        )
        rendered = json.dumps(plan, indent=2)
        if args.output:
            out_path = Path(args.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(rendered, encoding="utf-8")
        print(rendered)
        return 0

    if args.execution_mode == "sequential":
        validate_run_mode_safety(args)
        summary = execute_sequential_experiment(
            baseline_launch_command=args.baseline_launch_command,
            candidate_launch_command=args.candidate_launch_command,
            baseline_url=args.baseline_url,
            candidate_url=args.candidate_url,
            model_name=args.model_name,
            model_revision=args.model_revision,
            tokenizer_revision=args.tokenizer_revision,
            prompt_tokens=args.prompt_tokens,
            output_tokens=args.output_tokens,
            concurrency=args.concurrency,
            warmup_requests=args.warmup_requests,
            measured_requests=args.measured_requests,
            repetitions=args.repetitions,
            seed=args.seed,
            block_strategy=args.block_strategy,
            expected_diff_flag=args.expected_diff_flag,
            dataset_id=args.dataset_id,
            output_dir=args.output_dir,
            database_url=args.database_url,
            startup_timeout_s=args.startup_timeout_s,
            shutdown_timeout_s=args.shutdown_timeout_s,
            confirm_colocation=args.confirm_colocation,
        )
        print(json.dumps(summary, indent=2))
        return 0 if summary["status"] == "COMPLETED" else 1

    if (
        not args.candidate_url
        or args.baseline_pid is None
        or args.candidate_pid is None
    ):
        raise ValueError(
            "Concurrent mode requires --candidate-url, --baseline-pid, and --candidate-pid."
        )
    return _execute_concurrent_live_run(args)


if __name__ == "__main__":
    raise SystemExit(main())
