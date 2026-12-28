# Quality Evaluation

Performance optimizations—especially weight quantization, KV-cache quantization, precision changes, and speculative decoding—can alter model outputs and degrade task quality.

## Policy

- **Never** declare an optimization successful solely because throughput increased or latency decreased.
- Every `ExperimentComparison` must either attach a quality evaluation (`quality_baseline`, `quality_candidate`, `quality_delta`, `quality_status = VERIFIED | DEGRADED | INCONCLUSIVE`) or explicitly mark `quality_status = UNVERIFIED`.
- `outcome` must not be `IMPROVED` when `quality_status` is `UNVERIFIED` or `DEGRADED`.

## Quality Status Definitions

| `quality_status` | Meaning |
| --- | --- |
| `VERIFIED` | Baseline and candidate were evaluated using the same recorded method and met non-regression criteria. |
| `DEGRADED` | Candidate quality regressed beyond the configured tolerance. |
| `INCONCLUSIVE` | Evaluation ran, but variance or sample size prevented a reliable determination. |
| `UNVERIFIED` | No quality evaluation was executed or attached (must be surfaced prominently). |

## Planned Evaluation Methods (Post-Foundation)

1. Deterministic prompt-set regression checks (exact/normalized checks where appropriate).
2. Perplexity / log-likelihood delta on fixed evaluation corpora (with provenance recorded).
3. Task benchmark subsets (e.g., structured extraction, coding, or QA probes) selected to match the target workload.

All evaluation results must record the evaluation dataset, version, seed, decoding parameters, method, and provenance tag (`MEASURED` on real model outputs, `SIMULATED` in synthetic tests).

## Implemented Evaluation Suite (Step 5)

- **Versioned deterministic dataset**: `backend/app/experimentation/datasets/aipi_eval_v1.json` (`aipi_eval_v1` v`1.0.0`, 15 items covering `qa_reference`, `exact_match`, `structured_json`, `classification`, and `short_factual`). Explicitly documented as a regression probe — it does **not** measure general model quality.
- **Metrics (`app.experimentation.quality`)**: `exact_match`, `token_f1`, `task_accuracy` (with 95% CI), `json_validity`, `completion_rate`, and `invalid_output_rate`. Optional model-graded evaluation requires `ModelGradedEvaluatorMeta` (model, version, prompt, settings, limitations, optional cost) and is explicitly caveated as not unquestionable ground truth.
- **Paired gating**: `compare_quality_evaluations()` verifies matched `dataset_id`, `dataset_version`, `prompt_template_id`, and `sampling_params`, tracks quantization artifact/method, and enforces configurable `QualityGateThresholds`. Violations yield `QUALITY_REJECTED`; missing/incomplete evaluations yield `QUALITY_UNVERIFIED`.
