"""Read-only process-tree discovery for vLLM GPU co-location integration.

Expands a known vLLM parent PID into its descendant process tree without ever
signaling or terminating any process. Ancestry alone NEVER proves GPU association;
discovered PIDs must still be verified against NVML GPU UUID and compute PIDs.
"""

from __future__ import annotations

import importlib
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ProcessTreeDiscoveryResult(BaseModel):
    """Structured result of read-only vLLM process-tree inspection."""

    model_config = ConfigDict(extra="forbid")

    root_pid: int | None = None
    descendant_pids: list[int] = Field(default_factory=list)
    managed_pids: list[int] = Field(default_factory=list)
    psutil_available: bool = False
    missing_root: bool = False
    partial_tree: bool = False
    permission_errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


def _try_import_psutil() -> Any | None:
    try:
        return importlib.import_module("psutil")
    except ImportError:
        return None


def discover_vllm_process_tree(
    root_pid: int | None,
    *,
    psutil_module: Any | None = None,
) -> ProcessTreeDiscoveryResult:
    """Recursively discover child PIDs of ``root_pid`` strictly read-only.

    Never terminates or signals processes. Explicitly records missing parent
    processes, ``AccessDenied`` permission errors, and partial process trees.
    """
    if root_pid is None:
        return ProcessTreeDiscoveryResult(
            root_pid=None,
            warnings=["No vLLM parent PID supplied; cannot expand process tree."],
        )

    ps = psutil_module if psutil_module is not None else _try_import_psutil()
    if ps is None:
        return ProcessTreeDiscoveryResult(
            root_pid=root_pid,
            managed_pids=[root_pid],
            psutil_available=False,
            partial_tree=True,
            warnings=[
                (
                    "psutil is not installed; only the parent PID can be checked against NVML. "
                    "Child GPU worker PIDs cannot be discovered."
                )
            ],
        )

    no_such_exc = getattr(ps, "NoSuchProcess", LookupError)
    access_denied_exc = getattr(ps, "AccessDenied", PermissionError)
    descendants: list[int] = []
    permission_errors: list[str] = []
    warnings: list[str] = []
    missing_root = False
    partial_tree = False

    try:
        root_proc = ps.Process(root_pid)
        children = root_proc.children(recursive=True)
    except no_such_exc:
        missing_root = True
        warnings.append(
            f"Parent vLLM process PID {root_pid} not found (NoSuchProcess)."
        )
        return ProcessTreeDiscoveryResult(
            root_pid=root_pid,
            managed_pids=[],
            psutil_available=True,
            missing_root=True,
            partial_tree=False,
            warnings=warnings,
        )
    except access_denied_exc:
        partial_tree = True
        permission_errors.append(f"AccessDenied inspecting children of PID {root_pid}.")
        warnings.append(
            f"Permission denied reading descendants of PID {root_pid}; only parent PID retained."
        )
        return ProcessTreeDiscoveryResult(
            root_pid=root_pid,
            managed_pids=[root_pid],
            psutil_available=True,
            missing_root=False,
            partial_tree=True,
            permission_errors=permission_errors,
            warnings=warnings,
        )

    for child in children:
        try:
            child_pid = int(child.pid)
            # Trigger a read-only attribute check if provided so inaccessible children are surfaced.
            status_fn = getattr(child, "status", None)
            if callable(status_fn):
                status_fn()
            descendants.append(child_pid)
        except access_denied_exc:
            partial_tree = True
            permission_errors.append(
                f"AccessDenied inspecting child process of PID {root_pid}."
            )
            warnings.append(
                "Inaccessible child process encountered; process tree is partial."
            )
        except no_such_exc:
            partial_tree = True
            warnings.append(
                "Child process exited during process-tree scan; tree may be partial."
            )

    unique_descendants = sorted(set(descendants) - {root_pid})
    managed = sorted({root_pid, *unique_descendants})
    return ProcessTreeDiscoveryResult(
        root_pid=root_pid,
        descendant_pids=unique_descendants,
        managed_pids=managed,
        psutil_available=True,
        missing_root=missing_root,
        partial_tree=partial_tree,
        permission_errors=permission_errors,
        warnings=warnings,
    )
