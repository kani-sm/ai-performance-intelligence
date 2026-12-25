# Roofline Model

The Intelligence Engine uses analytical roofline modeling to estimate whether a workload phase is compute-bound or memory-bandwidth-bound. All analytically derived quantities are tagged `ESTIMATED`; hardware specification limits are tagged `THEORETICAL`.

## Core Equations

- **Arithmetic intensity (estimated):**
  $$I_{\text{est}} = \frac{\text{FLOPs}_{\text{est}}}{\text{Bytes}_{\text{est}}} \quad [\text{FLOP/byte}]$$
- **Ridge point (theoretical):**
  $$I_{\text{ridge}} = \frac{\text{peak\_compute\_tflops} \times 10^{12}}{\text{peak\_memory\_bandwidth\_gbps} \times 10^{9}} \quad [\text{FLOP/byte}]$$
- **Roofline upper bound:**
  $$P_{\text{roof}}(I) = \min\!\left(\text{peak\_compute\_tflops} \times 10^{12},\; I \times \text{peak\_memory\_bandwidth\_gbps} \times 10^{9}\right)$$

## LLM Phase Assumptions (Initial Analytical Model)

- **Prefill phase** (processing prompt tokens in parallel): Higher arithmetic intensity; often compute-bound at large batch sizes or long prompt lengths.
- **Decode phase** (autoregressive token generation): Typically dominated by reading model weights and KV cache per generated token; low arithmetic intensity at small batch sizes, often memory-bandwidth-bound.
- **Parameter & KV-cache byte estimates**: Derived from `ModelSpec` fields (`num_layers`, `hidden_size`, `num_attention_heads`, `num_kv_heads`, `head_dim`, `intermediate_size`, `vocab_size`, `param_count_b`, `weight_dtype`, `kv_dtype`) and workload token dimensions (`prompt_length`, `output_length`, `concurrency`).

## Explicit Limitations and Provenance

1. Model-derived FLOPs, bytes moved, and arithmetic intensity are **always** tagged `ESTIMATED` unless measured directly with validated hardware profiling counters.
2. Hardware ceilings (`peak_compute_tflops`, `peak_memory_bandwidth_gbps`) are **always** tagged `THEORETICAL` and never presented as achieved throughput.
3. Peak memory bandwidth uses `peak_memory_bandwidth_gbps` so the model applies uniformly to both HBM- and GDDR-based NVIDIA GPUs.
4. Theoretical rooflines ignore kernel launch overhead, collective communication (TP/PP), scheduler stalls, CPU tokenization, PCIe transfers, memory fragmentation, and thermal/power throttling. Findings must record these assumptions in `limitations_json`.
5. Comparing roofline ceilings against utilization percentages (`NVML memory-controller utilization` or DCGM `DRAM_ACTIVE`) is invalid without actual achieved bandwidth (`GB/s`). If achieved DRAM bandwidth is unavailable, keep roofline comparisons explicitly qualified as `ESTIMATED` / `UNAVAILABLE`.
