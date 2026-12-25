# AGENTS.md — Permanent Engineering Rules

This document defines the permanent, non-negotiable engineering rules for **AI Performance Intelligence**. All contributors and automated engineering agents must read and follow these rules before inspecting, designing, editing, testing, or committing code.

---

## 1. Product Definition

**AI Performance Intelligence** measures AI inference workloads, analyzes GPU and application behavior, identifies performance bottlenecks, recommends hardware-compatible configuration changes, and validates optimization outcomes.

- This repository is a technically rigorous AI inference performance engineering showcase designed with a future commercial product architecture.
- It must be more than a benchmark wrapper or monitoring dashboard: every claim must be traceable to normalized evidence, provenance labels, analytical reasoning, and validated comparison outcomes.

---

## 2. Initial Scope (Single-User MVP)

Build a focused, single-user MVP.

### Supported initially (real hardware)
- **Hardware / runtime:** NVIDIA GPUs, CUDA
- **Inference engine:** vLLM
- **Workload:** Text-generation workloads with open-weight models
- **Execution environment:** Linux GPU execution environments

### Supported adapter categories
- `synthetic` — Deterministic/simulated workloads and telemetry for development, testing, and showcase demos (never presented as real hardware data).
- `openai_compatible` — Generic OpenAI-compatible HTTP inference endpoints (application-level measurements; GPU telemetry only when explicitly verified as co-located).
- `vllm` — Native vLLM integration including version capture, `/metrics` inspection, and launch configuration validation.

### Explicit non-goals for the initial release
- **Do NOT implement** TGI, Ollama, or SGLang adapters.
- **Do NOT implement** authentication, multi-tenancy, billing, or a customer-side remote agent.

---

## 3. Architecture Boundaries

Strict unidirectional separation of concerns is required so every subsystem can be tested independently.

### Measurement Engine
- Collects facts only.
- Executes workloads against configured adapters.
- Collects hardware and application telemetry.
- Normalizes raw observations into canonical schemas.
- Persists observations (including raw payloads/names where required).

### Intelligence Engine
- Consumes **only** persisted normalized measurements, hardware profiles, and model specifications.
- Performs analytical modeling (e.g., roofline estimates, bottleneck classification).
- Identifies bottlenecks and generates evidence-based explanations.
- **HARD RULE:** Must **never** import measurement collectors, workload runners, or adapters.

### Experimentation Engine
- Manages baseline and candidate configurations.
- Validates configuration options and hardware compatibility.
- Coordinates experiment execution (or export-mode launch artifacts).
- Compares benchmark results statistically.
- Evaluates (or explicitly flags as unverified) output quality.
- Persists optimization outcomes.

### Interface Layer
- CLI
- FastAPI service
- React dashboard
- Report generation

### Dependency rules
- Each engine must be independently unit- and integration-testable without invoking external GPU servers or sibling engines.
- Enforce import boundaries with architecture tests as the codebase grows.
- Keep domain contracts and canonical schemas free of collector, HTTP, CLI, or UI framework dependencies.

---

## 4. Data Provenance and Diagnostic Honesty

Every metric value and every diagnostic finding **must** carry exactly one of the following provenance tags:

| Tag | Meaning |
| --- | --- |
| `MEASURED` | Directly observed from a real workload run, hardware API, profiler counter, or live server endpoint during the experiment. |
| `SIMULATED` | Produced by synthetic generators, mocks, or deterministic test fixtures. |
| `ESTIMATED` | Derived via analytical formulas or approximations from measured or known inputs (e.g., roofline arithmetic intensity from model architecture and token dimensions). |
| `THEORETICAL` | Specification sheet or hardware-limit value (e.g., peak FLOPS, theoretical peak memory bandwidth). |
| `UNAVAILABLE` | Required signal could not be collected, verified, or safely attributed. |

### Non-negotiable rules
- **Never** fabricate missing measurements or silently substitute defaults/zeros for missing telemetry.
- **Never** present `SIMULATED` data as real hardware (`MEASURED`) measurements.
- **Never** represent `THEORETICAL` peak hardware specifications as measured performance.
- **Every diagnostic finding** must reference its supporting `MetricSample` IDs.
- If the collected evidence is insufficient to reach a conclusion, return `INSUFFICIENT_EVIDENCE`.
- If the available evidence supports no significant bottleneck, return `NO_SIGNIFICANT_BOTTLENECK_DETECTED`.
- **Never** force a bottleneck finding when evidence is weak, conflicting, or absent.

---

## 5. Hardware and Measurement Correctness

Hardware metrics are frequently misused in inference tooling. Preserve exact physical semantics.

- **NVML memory utilization is NOT achieved memory bandwidth in GB/s.**
- Keep these six concepts strictly separate in schema names, units, storage, analytics, and UI labels:
  1. **GPU SM utilization** — compute engine occupancy/activity percentage.
  2. **VRAM capacity utilization** — allocated vs. total GPU memory capacity (bytes / percentage).
  3. **NVML memory-controller utilization** — fraction of sample period during which memory was being read or written (activity %, not throughput).
  4. **DCGM `DRAM_ACTIVE`** — fraction of cycles the DRAM interface is active (corroborating activity signal, **not** achieved GB/s).
  5. **Achieved DRAM bandwidth** — actual transferred bytes per second (`GB/s`).
  6. **Theoretical peak memory bandwidth** — hardware specification maximum (`GB/s`).
- Only report **achieved DRAM bandwidth** when supported by valid hardware profiler counters or a documented, validated measurement method. Otherwise mark it `UNAVAILABLE`.
- Arithmetic intensity derived from model architecture and workload dimensions must be tagged `ESTIMATED` unless directly measured with suitable profiling counters.
- Name the generic hardware specification field `peak_memory_bandwidth_gbps`. **Do NOT** call it `peak_hbm_bandwidth_gbps`, because supported NVIDIA GPUs include GDDR-based parts as well as HBM-based parts.

---

## 6. GPU Host Identity and Remote Execution

Telemetry attribution must be physically accurate.

- The NVML collector **must** run on the same physical host as the target GPU and vLLM process.
- A `localhost` / `127.0.0.1` URL does **not** prove the server is local — SSH tunnels, port forwards, and reverse proxies can make remote services appear local.
- Require **explicit co-location confirmation** before attaching host-level GPU telemetry to an inference endpoint.
- Where supported, collect and verify:
  - Collector host identity (e.g., hostname / machine identifier)
  - GPU UUID
  - NVML visibility of the target GPU
  - Association between the target vLLM process (PID/command) and the GPU
- If the process-to-GPU or collector-to-server association cannot be verified, mark the relationship `UNAVAILABLE`.
- **Never** attach local workstation/laptop GPU telemetry to a remote GPU server.

---

## 7. vLLM Behavior

- Record the **exact installed vLLM version** for every vLLM measurement session.
- **Do not** assume Prometheus metric names or labels are identical across vLLM versions.
- Always inspect `/metrics` and **persist raw metric names and values** before mapping/normalizing them into canonical `MetricSample` records.
- Modern vLLM versions may enable automatic prefix caching by default. Use **unique or randomized prompt prefixes** for ordinary baseline benchmarks unless the experiment explicitly targets prefix-cache-hit behavior (and record cache configuration/state).
- Verify **hardware compatibility** (GPU compute capability, VRAM capacity, driver/CUDA support, dtype support) before recommending precision or quantization options (e.g., FP8, BF16, INT4/AWQ/GPTQ).

---

## 8. Experiment Safety

- Startup flags (e.g., `--dtype`, `--gpu-memory-utilization`, `--max-model-len`, `--tensor-parallel-size`, quantization flags) typically require a server restart.
- **Never** silently restart an external inference server.
- Initially operate in **export mode**: generate a validated launch command and explicit configuration diff for user review and execution.
- Use **separate candidate server processes** for comparison experiments.
- **Never** modify production configuration automatically.
- **Never** claim a candidate setting was applied without verifying it against the running server's observed configuration.

---

## 9. Output Quality Evaluation

- Optimizations such as quantization, KV-cache quantization, and speculative decoding can degrade output quality.
- **Never** mark an optimization successful solely because throughput or latency improved.
- Every optimization outcome must either attach a quality evaluation result (with method and provenance) or explicitly mark output quality as **unverified**.

---

## 10. Statistical Correctness

- Use **independent benchmark repetitions** (separate trials) when comparing baseline and candidate configurations.
- Require **at least three (3) independent repetitions** for initial comparisons.
- Three repetitions do **not** automatically prove statistical significance.
- Increase repetitions when variance is high or confidence intervals overlap / are inconclusive.
- **Never** treat individual requests within a single trial as independent experiment repetitions.
- Report dispersion (e.g., min/median/max, standard deviation, or confidence intervals) alongside central tendency rather than single-run point estimates.

---

## 11. Security

- **Do not** commit secrets, API keys, tokens, or credentials.
- **Do not** log credentials, authorization headers, or secret environment variables.
- **Do not** execute arbitrary shell commands constructed from user input.
- Validate all configuration options against explicit allowlists/schemas before generating commands or executing processes.
- Use safe subprocess invocation (argument lists with `shell=False`; never unsanitized string interpolation).
- Validate and restrict file paths (prevent path traversal and unintended overwrites outside permitted directories).
- Restrict remote execution to explicitly approved, documented targets.
- Require **explicit user approval** before executing any experiment or launching/stopping processes.

---

## 12. Engineering Workflow

Follow this sequence for every implementation stage:

1. Read `AGENTS.md`.
2. Inspect relevant files and existing tests.
3. Prepare a short, concrete implementation plan.
4. Implement incrementally within architecture boundaries.
5. Run relevant automated tests (and linters/type checks once configured).
6. Inspect actual command and test outputs carefully.
7. Fix all failures without suppressing or weakening assertions.
8. Update documentation impacted by the change.
9. Report exact test commands and exact observed results.
10. Show the Git diff for review.
11. Commit the completed stage with a clear, scoped message.

### Honesty rules
- **Never** claim a test passed unless it was actually executed and its output inspected.
- **Never** claim real-GPU validation passed unless the experiment actually ran on physical NVIDIA GPU hardware.
- If a check cannot be run in the current environment (e.g., no NVIDIA GPU present), state that explicitly and record it as not run / unverified.
