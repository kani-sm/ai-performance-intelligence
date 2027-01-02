# AI Performance Intelligence — Next Steps & Roadmap

**Last Updated:** `2027-01-02`
**Baseline:** `master` @ `6f159f3` (synced with `origin/master`) + uncommitted `scripts/capture_real_gpu.py` Ruff fix & updated root protocol docs.

---

## 1. Immediate Next Tasks (Recommended Execution Order)

| Priority | Task | Dependencies / Blockers | Notes |
| --- | --- | --- | --- |
| **P0** | *(Done `2027-01-02`, Py `3.13.3`)* **Full backend `pytest` + `validation_agent/tests/` + Ruff check/format** | Completed locally (`backend`: `144 passed`, `validation_agent`: `106 passed`, post-fix `capture_real_gpu.py` tests: `19 passed`, Ruff clean `89/89` + `46/46`). | Uncommitted: `scripts/capture_real_gpu.py` Ruff fix + updated root docs. |
| **P1** | *(Done `2027-01-02`)* **Scoped commits & push** (`4c73dd4`..`6f159f3` on `origin/master`). | Completed with explicit user approval. | Optional: approve commit/push of the P0 `scripts/capture_real_gpu.py` Ruff fix + doc updates. |
| **P2** | *(Done `2027-01-02`)* **Pin `transformers>=4.45.0,<4.50.0` in `deployment/gpu/requirements-gpu.txt`** | Completed with user approval. | Prevents `transformers 5.x` startup crash observed with `vllm==0.7.3` in Colab L4 runs. |
| **P3** | *(Done `2027-01-02`)* **Clean Colab checkout at `ed61454`** | Cloned cleanly into `/content/aipi_ed61454` (left historical Drive backup `working_project_from_backup` untouched). | `15/19` key files differed on the old Drive backup. |
| **P4** | *(Done `2027-01-02`)* **Python `3.12.3` verification on Colab** | Ruff clean (`135/135`), `backend/tests` **`141 passed, 4 skipped in 44.18s`**, `validation_agent/tests` **`106 passed in 2.19s`**, Run E **`NEGATIVE_CONTROL_PARTIAL_EVIDENCE`** (`0` detected, `6` healthy, `3` insufficient across `3/3` reps). | Saved in `colab_l4_p4_p5_20270102T115042Z`. Upgraded Stage 1, Stage 2A, `validation_agent` to **L4**. |
| **P5** | *(Done `2027-01-02`)* **Stage 0A — Read-only `vllm==0.7.3` source inspection** | Completed in Colab Python `3.12.3` (`stage_0a_vllm_073_inspection.txt`). | Confirmed `vllm:request_queue_time_seconds`, `vllm:time_in_queue_requests`, `vllm:num_preemptions_total`, and `sequence.py:810` `time_in_queue` definition. |

---

## 2. Pending Implementation & Integration Work

1. *(Resolved `2027-01-02` — already active)* **Client-side streaming TTFT/TPOT/E2E capture in `scripts/run_real_gpu_optimization_experiment.py`:**
   - Verified directly against `l4_run_f.db` that `VLLMAdapter._execute_single_request()` already streamed and persisted `MEASURED` `ttft_ms.*`, `tpot_ms.*`, `e2e_latency_ms.*`, and `gpu_vram_used_bytes`. Original Run F row showed `UNAVAILABLE` only because Drive ran pre-Prompt-`07.9` `comparison.py`. Recomputed artifact saved in `data/validation_runs_l4_20270102/l4_live_run_f_20270102T103343Z/run_f_recomputed_comparison_current_code.json` (`REGRESSED`). Regression test added to `backend/tests/test_real_gpu_opt_script.py`.
   - Next action to close this on Colab is **P3** (sync latest `master` to Drive/Colab so live runs execute current `comparison.py`).
2. **Compact L4 evidence archived (`data/validation_runs_l4_20270102/`):** `69` compact files + `SHA256_MANIFEST.json` (hashing all `23` Drive files) committed locally and pushed to `origin/master`. Historical T4 rows in `backend/ai_perf_intel.db` remain untouched.
3. *(Done `2027-01-02`)* **Reconciled stale documentation:** Updated `docs/IMPLEMENTATION_PLAN.md`, `docs/LIMITATIONS.md`, and `docs/REAL_GPU_OPTIMIZATION_VALIDATION_REPORT.md` (`docs/INDEPENDENT_AUDIT_REPORT.md` preserved as immutable `2026-12-29` Step 7 snapshot).
4. **Decide on local Python `3.12` venv alignment:**
   - Local Windows `backend\.venv` and `.venv` are currently Python `3.13.3` while policy requires Python `3.12`. Recreate only after explicit user approval.
5. **NCU multi-kernel aggregation design (future Stage 2B):**
   - Requires verified kernel execution-order, CUDA stream, and NCU replay-pass metadata before lifting `multi_kernel_aggregation_disabled_missing_execution_evidence`.
6. **Optional statistical enhancement:**
   - Evaluate paired/block-aware statistical comparison for counterbalanced sequential blocks (`ABBA`/`BAAB`), currently using unpaired Welch's t-test.

---

## 3. Pending GPU Experiments & Validation (L5 / L6)

1. **Run F follow-up with higher repetition count (e.g., `5–7` trials/config) + streaming latency capture:**
   - Narrow overlapping 95% Welch t-CIs on `gpu-memory-utilization 0.25 → 0.50` (currently `INCONCLUSIVE`, `+3.30%` req/s, `+1.85%` tok/s, `QUALITY_PASS`).
2. **Positive preemption Run B (`preemption_delta > 0`):**
   - Tested `--gpu-memory-utilization 0.18 --swap-space 0 --max-num-seqs 64` (`c=64, P=2048, O=512`, BF16) on L4 (`colab_l4_l5_l6_20270102T115635Z/l4_run_b_preempt_pos.json`) → `kv_max = 99.00%`, **`preemption_delta = 0.0`**. Next attempt needs a larger KV-per-token model (e.g., 7B) or longer output/higher admission pressure to validate `Rule A` positive path on real hardware.
3. **Real-GPU compute / Tensor Core profiler capture (L4 SM `8.9`):**
   - Counter discovery completed (`2027-01-02`): **`56` metrics verified** (`l4_ncu_compute_metrics.txt`, including `sm__pipe_tensor_cycles_active_v2`, `sm__pipe_tensor_op_hmma_cycles_active_v2`, `smsp__sass_thread_inst_executed_op_{dfma,fadd,ffma,fmul}_pred_on`). Next step is designing a bounded `ncu` capture + parser before lifting `GPU_COMPUTE_SATURATION` from `INSUFFICIENT_EVIDENCE`.
4. **End-to-end Run C → `ncu_importer.py` → `Rule C` verification:**
   - Verify single-kernel canonical `dram_bandwidth_achieved_gbps` import + sourced `THEORETICAL` L4 `peak_memory_bandwidth_gbps` (`300 GB/s` GDDR6) inside an isolated SQLite DB.
5. **Cross-hardware / cross-session validation:**
   - Beyond single-session T4 (`vLLM 0.34.0`) and L4 (`vLLM 0.7.3`) runs (e.g., A100/H100 when available).

---

## 4. Technical Blockers & Approvals Needed

- **No physical NVIDIA GPU locally** (Windows CPU-only host); L4/GPU runs require Google Colab or a rented Linux CUDA host.
- **Google Drive raw evidence root** (`G:\My Drive\AIPI\validation_runs\`) is outside this repository workspace and not directly verified in this local session.
- **Explicit user approval required before:** Git commits/pushes, dependency changes/pinning, recreating venvs on Python `3.12`, syncing files to Google Drive, persistent DB writes, or launching live GPU workloads.
- **Root cleanup decision pending:** Whether to keep or remove temporary untracked review archives (`aipi-prompt-07-*-review.zip`, `git_diff.txt`, `validation_agent_releases/`).

---

## 5. Deferred Non-MVP Scope

Per `AGENTS.md`: authentication, multi-tenancy, billing, remote customer-side agent, and TGI/Ollama/SGLang adapters remain intentionally deferred.
