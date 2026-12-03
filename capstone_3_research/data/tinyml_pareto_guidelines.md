# TinyML & Edge AI Pareto Benchmark Guidelines

## Hardware Resource & Power Budgets
- Maximum on-chip SRAM footprint for Cortex-M / ESP32-S3 class MCUs: `sram_kb <= 256 KB` for tier-1 deployment.
- Maximum sustained inference power envelope for battery-powered edge nodes: `power_mw <= 100.0 mW`.
- Ultra-low-power always-on wake-word or anomaly triggers should target `power_mw <= 30.0 mW` and `latency_ms <= 15.0 ms`.

## Pareto Optimality & Trade-Off Analysis
- A model is Pareto-optimal in the `(latency_ms, f1_score)` plane if no other valid model achieves both strictly lower or equal `latency_ms` and strictly higher or equal `f1_score` (with at least one strict inequality).
- Quantization (INT8, INT4, or ternary weights) typically reduces SRAM footprint by 2x-4x and latency by 1.5x-3x, with acceptable F1 degradation (< 0.03) when combined with quantization-aware training (QAT).
- Models exceeding `latency_ms > 50.0 ms` or `f1_score < 0.85` must be flagged as non-compliant for real-time production deployment, even if they sit on the unconstrained Pareto frontier.

## Citation & Reproducibility Standards
- Every reported benchmark synthesis must include BibTeX-ready metadata (`paper_id`, `title`, `authors`, `year`, `venue`) for all qualified production candidates.
- Malformed records containing `null`, `NaN`, `Inf`, or non-numeric metrics must be quarantined prior to Pareto frontier computation.
