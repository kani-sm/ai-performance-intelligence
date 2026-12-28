#!/usr/bin/env python3
"""Reproducible single-dimension real-GPU optimization experiment runner.

Strictly enforces AGENTS.md and Prompt 05.1 rules:
- NEVER restarts or modifies an external vLLM server automatically.
- Requires two SEPARATE user-managed vLLM processes (baseline and candidate).
- NEVER fabricates measurements or substitutes synthetic data for missing GPU signals.
- Randomizes baseline/candidate trial order with >= 3 independent trials per config.
- Records config SHA-256 hashes, raw outputs, telemetry, and provenance tags.
- Runs the identical deterministic quality dataset against both live servers.
- Persists outcomes strictly through existing Experimentation Engine & Quality Gate APIs.

Modes:
  plan  CPU-safe read-only Export Mode plan + compatibility check + randomized schedule.
  run   Execute real-GPU baseline vs. candidate experiment against two live vLLM servers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from sqlalchemy.orm import sessionmaker  # noqa: E402

from app.core.enums import (  # noqa: E402
    CacheControlPolicy,
    ExecutionMode,
    OptimizationExperimentStatus,
    ProvenanceTag,
    QualityEvaluationStatus,
)
from app.core.security import validate_launch_command_no_secrets  # noqa: E402
from app.data.database import create_db_engine, get_session_factory  # noqa: E402
from app.data.models import (  # noqa: E402
    BenchmarkRun,
    BottleneckFinding,
    HardwareProfile,
    ModelSpec,
    OptimizationExperiment,
    QualityEvaluation,
    Workload,
)
from app.experimentation import (  # noqa: E402
    DEFAULT_DATASET_ID,
    QualityGateThresholds,
    compute_flag_diff,
    evaluate_outputs,
    finalize_optimization_outcome,
    generate_export_artifact,
    generate_recommendations_for_findings,
    load_quality_dataset,
    validate_vllm_config,
    verify_applied_config,
)
from app.experimentation.export_mode import parse_vllm_command_flags  # noqa: E402
from app.measurement import (  # noqa: E402
    BenchmarkRunConfig,
    BenchmarkRunner,
    HardwareDiscoveryCollector,
    RequestInvocation,
    RequestObservation,
    TelemetrySampler,
    VLLMAdapter,
    verify_gpu_colocation,
)
from app.measurement.contracts import WorkloadConfig  # noqa: E402

DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "traces" / "opt_experiments"
MIN_TRIALS_PER_CONFIG = 3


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


def validate_single_dimension_diff(
    baseline_config: dict[str, Any],
    candidate_config: dict[str, Any],
) -> dict[str, Any]:
    """Compute diff and verify whether exactly one configuration dimension changed."""
    diff = compute_flag_diff(baseline_config, candidate_config)
    return {
        **diff,
        "baseline_config_hash": canonical_config_hash(baseline_config),
        "candidate_config_hash": canonical_config_hash(candidate_config),
    }


def build_experiment_plan(
    *,
    finding_id: str,
    baseline_config: dict[str, Any],
    candidate_config_delta: dict[str, Any],
    repetitions_per_config: int = MIN_TRIALS_PER_CONFIG,
    seed: int = 42,
    candidate_port: int = 8001,
    database_url: str | None = None,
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
            validation = validate_vllm_config(
                merged_candidate,
                hardware=hw,
                model_spec=ms,
                vllm_version=baseline_run.vllm_version,
            )
            export_artifact = generate_export_artifact(
                baseline_run=baseline_run,
                model_spec=ms,
                hardware=hw,
                baseline_config=baseline_config,
                candidate_config_delta=candidate_config_delta,
                candidate_port=candidate_port,
            )
            schedule = build_randomized_trial_schedule(
                repetitions_per_config, seed=seed
            )

            return {
                "mode": "PLAN_ONLY_NO_GPU_EXECUTED",
                "generated_at": datetime.now(UTC).isoformat(),
                "finding_id": finding.id,
                "finding_category": finding.category,
                "finding_status": finding.status,
                "supporting_metric_ids": list(finding.supporting_metric_ids),
                "baseline_run_id": baseline_run.id,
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
                "compatibility": validation.model_dump(),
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
                errors[item_id] = f"{type(exc).__name__}: {exc}"
    return outputs, errors


def validate_run_mode_safety(args: argparse.Namespace) -> None:
    """Enforce mandatory Prompt 05.1 live-run safety checks before touching any server."""
    if not args.i_confirm_separate_servers:
        raise ValueError(
            "Live run requires --i-confirm-separate-servers confirming baseline and candidate "
            "run in separate user-managed processes (this script never restarts external servers)."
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


def _execute_live_run(args: argparse.Namespace) -> int:
    """Execute randomized baseline vs. candidate trials on real GPU hardware and persist."""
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

    def _make_executor(adapter: VLLMAdapter, benchmark_id: str):
        def _exec(inv: RequestInvocation) -> RequestObservation:
            wl_cfg = WorkloadConfig(
                benchmark_id=benchmark_id,
                model_name=args.model_name,
                prompt_length=inv.prompt_length,
                output_length=inv.output_length,
                request_count=args.measured_requests,
                warmup_request_count=args.warmup_requests,
                concurrency=args.concurrency,
                seed=args.seed,
                cache_control=CacheControlPolicy.UNIQUE_PREFIXES.value,
                temperature=0.0,
            )
            timing = adapter._execute_single_request(  # noqa: SLF001
                wl_cfg, inv.request_index, inv.prompt, inv.is_warmup
            )
            return RequestObservation(
                succeeded=timing.succeeded,
                ttft_ms=timing.ttft_ms,
                tpot_ms=timing.tpot_ms,
                end_to_end_latency_ms=timing.end_to_end_latency_ms,
                input_tokens=timing.input_tokens,
                output_tokens=timing.output_tokens,
                error=timing.error,
            )

        return _exec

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
            run_id = f"{experiment_id}_{role.upper()}_R{rep_idx}"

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
                _make_executor(adapter, run_id),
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

        # Quality evaluation against both live servers with identical parameters.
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
    plan_p.add_argument("--output", default=None)

    run_p = sub.add_parser(
        "run", help="Execute experiment against two separate live vLLM servers."
    )
    run_p.add_argument("--baseline-url", required=True)
    run_p.add_argument("--candidate-url", required=True)
    run_p.add_argument("--baseline-launch-command", required=True)
    run_p.add_argument("--candidate-launch-command", required=True)
    run_p.add_argument("--baseline-pid", type=int, required=True)
    run_p.add_argument("--candidate-pid", type=int, required=True)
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
    run_p.add_argument("--dataset-id", default=DEFAULT_DATASET_ID)
    run_p.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    run_p.add_argument("--confirm-colocation", action="store_true")
    run_p.add_argument("--i-confirm-separate-servers", action="store_true")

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
        )
        rendered = json.dumps(plan, indent=2)
        if args.output:
            out_path = Path(args.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(rendered, encoding="utf-8")
        print(rendered)
        return 0
    return _execute_live_run(args)


if __name__ == "__main__":
    raise SystemExit(main())
