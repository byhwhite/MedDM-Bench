# B1 VLM Probability Output Interface Ablation

Compare ranking (`AUROC`), probability calibration (`Brier`), and inference latency (`Latency / Tokens`) for `Qwen2.5-VL-7B-Instruct` and `Lingshu-32B` across two probability extraction interfaces:

- **Single-forward (`Yes`/`No` logits)**: runs one autoregressive forward step, reads raw first-token logits for `Yes` and `No`, normalizes via softmax, and logs token-probability coverage.
- **Structured JSON (`256`-token budget)**: uses the formal evaluation prompt and JSON parser, recording invalid output reasons alongside valid paired metrics.

Paired patient-clustered bootstrap (`2,000` resamples) is computed on shared valid records across both interfaces using deterministic BF16 + SDPA decoding (`batch_size=1`).

## Scripts

- `run.py`: shardable VLM inference runner (`--model`, `--checkpoint`, `--smoke` / `--shard`).
- `score.py`: paired AUROC, Brier, coverage, latency, and token accounting (`--shards N`).
- `run_local_subset.py`: balanced 12-task subset ablation (`16` positive + `16` negative per task, one item per patient).

Summary CSVs are included under [`03_eval_suite/b1_summary/`](../../03_eval_suite/b1_summary/).
