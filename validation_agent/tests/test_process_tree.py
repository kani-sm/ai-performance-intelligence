"""Isolated unit tests for Stage 5 read-only process-tree & GPU co-location integration."""

from __future__ import annotations

from validation_agent.validators.inference import evaluate_colocation_status
from validation_agent.validators.process_tree import discover_vllm_process_tree


class _FakeNoSuchProcess(Exception):
    pass


class _FakeAccessDenied(Exception):
    pass


class _FakeChild:
    def __init__(self, pid: int, *, deny_access: bool = False) -> None:
        self.pid = pid
        self._deny_access = deny_access

    def status(self) -> str:
        if self._deny_access:
            raise _FakeAccessDenied("denied")
        return "running"

    def terminate(self) -> None:
        raise AssertionError("Process-tree discovery must never terminate processes.")

    def kill(self) -> None:
        raise AssertionError("Process-tree discovery must never kill processes.")

    def send_signal(self, _sig: int) -> None:
        raise AssertionError("Process-tree discovery must never signal processes.")


class _FakeProcess:
    def __init__(self, pid: int, children: list[_FakeChild]) -> None:
        self.pid = pid
        self._children = children

    def children(self, recursive: bool = True) -> list[_FakeChild]:
        assert recursive is True
        return self._children

    def terminate(self) -> None:
        raise AssertionError("Process-tree discovery must never terminate processes.")

    def kill(self) -> None:
        raise AssertionError("Process-tree discovery must never kill processes.")


class _FakePsutil:
    NoSuchProcess = _FakeNoSuchProcess
    AccessDenied = _FakeAccessDenied

    def __init__(
        self,
        *,
        children: list[_FakeChild] | None = None,
        missing_root: bool = False,
        deny_root: bool = False,
    ) -> None:
        self._children = children or []
        self._missing_root = missing_root
        self._deny_root = deny_root

    def Process(self, pid: int) -> _FakeProcess:
        if self._missing_root:
            raise _FakeNoSuchProcess(f"PID {pid} not found")
        if self._deny_root:
            raise _FakeAccessDenied(f"Access denied to {pid}")
        return _FakeProcess(pid, self._children)


def test_parent_and_child_pid_discovery_integrates_with_nvml_colocation() -> None:
    ps = _FakePsutil(children=[_FakeChild(4001), _FakeChild(4002)])
    tree = discover_vllm_process_tree(4000, psutil_module=ps)

    assert tree.root_pid == 4000
    assert tree.descendant_pids == [4001, 4002]
    assert tree.managed_pids == [4000, 4001, 4002]
    assert tree.partial_tree is False
    assert tree.missing_root is False

    # With matching NVML GPU UUID + child worker PID -> VERIFIED.
    verified = evaluate_colocation_status(
        endpoint_url="http://127.0.0.1:8000",
        confirm_colocation=True,
        gpu_uuid="GPU-l4-1111",
        managed_vllm_pids=tree.managed_pids,
        gpu_process_pids=[4002],
    )
    assert verified["association_status"] == "VERIFIED"
    assert verified["matched_gpu_pids"] == [4002]

    # Ancestry alone WITHOUT NVML evidence remains UNAVAILABLE.
    unverified_no_nvml = evaluate_colocation_status(
        endpoint_url="http://127.0.0.1:8000",
        confirm_colocation=True,
        gpu_uuid=None,
        managed_vllm_pids=tree.managed_pids,
        gpu_process_pids=[],
    )
    assert unverified_no_nvml["association_status"] == "UNAVAILABLE"
    assert unverified_no_nvml["attach_gpu_telemetry"] is False


def test_missing_parent_and_inaccessible_child_reported_explicitly() -> None:
    missing = discover_vllm_process_tree(
        9999, psutil_module=_FakePsutil(missing_root=True)
    )
    assert missing.missing_root is True
    assert missing.managed_pids == []

    partial = discover_vllm_process_tree(
        4000,
        psutil_module=_FakePsutil(
            children=[_FakeChild(4001), _FakeChild(4002, deny_access=True)]
        ),
    )
    assert partial.partial_tree is True
    assert partial.managed_pids == [4000, 4001]
    assert len(partial.permission_errors) == 1

    denied_root = discover_vllm_process_tree(
        4000, psutil_module=_FakePsutil(deny_root=True)
    )
    assert denied_root.partial_tree is True
    assert denied_root.managed_pids == [4000]
    assert len(denied_root.permission_errors) == 1


def test_none_parent_pid_returns_empty_managed_set() -> None:
    res = discover_vllm_process_tree(None, psutil_module=_FakePsutil())
    assert res.managed_pids == []
    assert any("No vLLM parent PID" in w for w in res.warnings)
