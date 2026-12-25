# Contributing to AI Performance Intelligence

Thank you for contributing to **AI Performance Intelligence**. Before making any changes, read [AGENTS.md](./AGENTS.md) — it contains the permanent engineering rules for scope, architecture boundaries, data provenance, measurement correctness, GPU co-location, vLLM handling, experiment safety, quality evaluation, statistics, and security.

## Quick Rules

- **Respect the MVP scope:** Single-user MVP targeting NVIDIA GPUs, CUDA, vLLM, open-weight text-generation models on Linux, with `synthetic`, `openai_compatible`, and `vllm` adapters. Do not add TGI, Ollama, SGLang, auth, multi-tenancy, billing, or customer-side agents.
- **Preserve architecture boundaries:** Keep Measurement Engine, Intelligence Engine, Experimentation Engine, and Interface layers strictly separated and independently testable. The Intelligence Engine must never import collectors or adapters.
- **Tag provenance honestly:** Every metric and finding must carry `MEASURED`, `SIMULATED`, `ESTIMATED`, `THEORETICAL`, or `UNAVAILABLE`. Diagnostics must cite supporting `MetricSample` IDs or return `INSUFFICIENT_EVIDENCE` / `NO_SIGNIFICANT_BOTTLENECK_DETECTED`.
- **Protect hardware semantics:** Do not confuse NVML memory-controller utilization or DCGM `DRAM_ACTIVE` with achieved DRAM bandwidth (`GB/s`). Use `peak_memory_bandwidth_gbps` for peak bandwidth specs.
- **Keep experiments safe:** Use export mode by default, never silently restart external servers, require explicit user approval before execution, and require quality evaluation (or explicitly mark output quality unverified).
- **Keep comparisons statistically sound:** Use at least 3 independent repetitions (never treat requests within one trial as independent trials).

## Stage Workflow

Every change follows the 11-step workflow defined in Section 12 of [AGENTS.md](./AGENTS.md):

1. Read `AGENTS.md`.
2. Inspect relevant files.
3. Write a short implementation plan.
4. Implement incrementally.
5. Run tests.
6. Inspect actual outputs.
7. Fix failures.
8. Update documentation.
9. Report exact test results.
10. Show the Git diff.
11. Commit the completed stage.

## Pull Request / Commit Checklist

- [ ] Changes respect `AGENTS.md` architecture boundaries and MVP scope.
- [ ] New or modified metrics/findings carry accurate provenance tags.
- [ ] No secrets, credentials, or unsafe shell execution introduced.
- [ ] Tests executed and exact results reported honestly (including noting when real-GPU tests were not run).
- [ ] Git diff reviewed and commit message clearly identifies the completed stage.
