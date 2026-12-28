"""Explicit GPU host co-location verification preventing misattributed telemetry."""

from urllib.parse import urlparse

from app.core.enums import ProvenanceTag
from app.measurement.contracts import CoLocationVerification
from app.measurement.hardware_discovery import get_collector_host_identity

_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "0.0.0.0"})


def _is_localhost_endpoint(endpoint_url: str | None) -> bool:
    if not endpoint_url:
        return False
    parsed = urlparse(endpoint_url)
    host = (parsed.hostname or "").lower()
    return host in _LOOPBACK_HOSTS


def verify_gpu_colocation(
    *,
    endpoint_url: str | None,
    explicit_colocation_confirmed: bool,
    gpu_uuid: str | None = None,
    target_pid: int | None = None,
    gpu_process_pids: list[int] | None = None,
    allowed_target_pids: set[int] | list[int] | None = None,
) -> CoLocationVerification:
    """Verify whether host NVML telemetry can safely attach to the target inference server.

    Rules (AGENTS.md Section 6):
    - Never trust ``localhost`` / ``127.0.0.1`` URLs (SSH tunnels/proxies mask remote hosts).
    - Require ``explicit_colocation_confirmed=True``.
    - Where supported, verify ``gpu_uuid`` and ``target_pid`` presence in NVML GPU process list.
    - When ``allowed_target_pids`` is supplied, ``target_pid`` must also belong to that
      verified managed PID set.
    - When unverified, mark association ``UNAVAILABLE`` and disable GPU telemetry attachment.
    """
    collector_host_id, collector_hostname = get_collector_host_identity()
    is_local_url = _is_localhost_endpoint(endpoint_url)
    pids = list(gpu_process_pids or [])
    warnings: list[str] = []

    if is_local_url:
        warnings.append(
            "Endpoint URL uses a loopback address (localhost/127.0.0.1). Loopback does not "
            "prove co-location because SSH tunnels, port forwards, or reverse proxies can "
            "expose a remote GPU server locally."
        )

    if not explicit_colocation_confirmed:
        warnings.append(
            "Explicit co-location confirmation was not provided. Host-level GPU telemetry "
            "will NOT be attached to this inference endpoint; GPU-to-vLLM association is "
            "marked UNAVAILABLE."
        )
        return CoLocationVerification(
            endpoint_url=endpoint_url,
            is_localhost_url=is_local_url,
            explicit_colocation_confirmed=False,
            collector_host_id=collector_host_id,
            collector_hostname=collector_hostname,
            gpu_uuid=None,
            target_pid=target_pid,
            gpu_process_pids=[],
            process_gpu_associated=False,
            association_status="UNAVAILABLE",
            attach_gpu_telemetry=False,
            provenance=ProvenanceTag.UNAVAILABLE,
            warnings=warnings,
        )

    if not gpu_uuid:
        warnings.append(
            "Co-location was confirmed, but no GPU UUID was discovered via NVML. "
            "GPU-to-vLLM association is marked UNAVAILABLE."
        )
        return CoLocationVerification(
            endpoint_url=endpoint_url,
            is_localhost_url=is_local_url,
            explicit_colocation_confirmed=True,
            collector_host_id=collector_host_id,
            collector_hostname=collector_hostname,
            gpu_uuid=None,
            target_pid=target_pid,
            gpu_process_pids=pids,
            process_gpu_associated=False,
            association_status="UNAVAILABLE",
            attach_gpu_telemetry=False,
            provenance=ProvenanceTag.UNAVAILABLE,
            warnings=warnings,
        )

    if allowed_target_pids is not None and (
        target_pid is None or target_pid not in set(allowed_target_pids)
    ):
        warnings.append(
            "Target PID is not in the verified managed process tree. "
            "GPU-to-vLLM association is marked UNAVAILABLE; arbitrary GPU PIDs are rejected."
        )
        return CoLocationVerification(
            endpoint_url=endpoint_url,
            is_localhost_url=is_local_url,
            explicit_colocation_confirmed=True,
            collector_host_id=collector_host_id,
            collector_hostname=collector_hostname,
            gpu_uuid=gpu_uuid,
            target_pid=target_pid,
            gpu_process_pids=pids,
            process_gpu_associated=False,
            association_status="UNAVAILABLE",
            attach_gpu_telemetry=False,
            provenance=ProvenanceTag.UNAVAILABLE,
            warnings=warnings,
        )

    if target_pid is None or target_pid not in pids:
        warnings.append(
            "Target vLLM PID could not be verified on the discovered GPU process list. "
            "GPU-to-vLLM association is marked UNAVAILABLE; local GPU telemetry will not "
            "be attached to a potentially remote server."
        )
        return CoLocationVerification(
            endpoint_url=endpoint_url,
            is_localhost_url=is_local_url,
            explicit_colocation_confirmed=True,
            collector_host_id=collector_host_id,
            collector_hostname=collector_hostname,
            gpu_uuid=gpu_uuid,
            target_pid=target_pid,
            gpu_process_pids=pids,
            process_gpu_associated=False,
            association_status="UNAVAILABLE",
            attach_gpu_telemetry=False,
            provenance=ProvenanceTag.UNAVAILABLE,
            warnings=warnings,
        )

    return CoLocationVerification(
        endpoint_url=endpoint_url,
        is_localhost_url=is_local_url,
        explicit_colocation_confirmed=True,
        collector_host_id=collector_host_id,
        collector_hostname=collector_hostname,
        gpu_uuid=gpu_uuid,
        target_pid=target_pid,
        gpu_process_pids=pids,
        process_gpu_associated=True,
        association_status="VERIFIED",
        attach_gpu_telemetry=True,
        provenance=ProvenanceTag.MEASURED,
        warnings=warnings,
    )
