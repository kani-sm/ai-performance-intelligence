# L4 Colab Validation Results (`2027-01-02`) — Compact Archive & Manifest

This directory contains the compact reports, manifests, Nsight Compute CSVs, parsed NCU samples, Run E diagnostic evaluation JSON, and paired Run F quality evaluation JSONs copied from Google Drive (`G:\My Drive\AIPI\validation_runs\` / `/content/drive/MyDrive/AIPI/validation_runs/`).

- **Summary report:** [COLAB_L4_LIVE_VALIDATION_SUMMARY.md](../../docs/COLAB_L4_LIVE_VALIDATION_SUMMARY.md)
- **Integrity manifest:** [SHA256_MANIFEST.json](./SHA256_MANIFEST.json) (includes exact byte sizes and SHA-256 digests for **both** the compact files committed here and the large raw JSON/DB/log artifacts retained on Google Drive).

## Why Large Files Are Excluded From Git

- Raw SQLite database (`l4_run_f.db`, ~56.6 MB) and `*.log` files are ignored by `.gitignore`.
- Large raw per-trial/trace JSON exports (`summary.json` ~48.7 MB, `l4_run_b_hp_preemption.json` ~20.6 MB, `l4_run_e_negative_control.json` ~10.2 MB, `l4_run_b_preemption.json` ~10.1 MB, and Run F trial JSONs ~6.7–8.2 MB each) are retained on Google Drive and cross-referenced by exact SHA-256 in `SHA256_MANIFEST.json`.
- Nothing in `backend/ai_perf_intel.db` (historical Tesla T4 / `vLLM 0.34.0`) was modified.
