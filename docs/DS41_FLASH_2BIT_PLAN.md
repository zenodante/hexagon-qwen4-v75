# DeepSeek-V4.1-Flash-1214 2-bit (GSQ-RCO `IQ2_XXS`) on VENTUNO Q

Branch: `exp/v75-ds41-flash-2bit` (branched from `main` @ `a00772b`)

## Target Checkpoint

Source: `ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF` (2.00 bpw backbone + shared `IQ4_NL` Engram)

- Board destination: `/home/arduino/ventuno-q-qwen4/models/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS`
- Total size: `249.401 GB` (`232.273 GiB`):
  - `DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00001-of-00005.gguf` (`5.78 MB`)
  - `DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00002-of-00005.gguf` (`39.82 GB`)
  - `DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00003-of-00005.gguf` (`39.19 GB`)
  - `DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00004-of-00005.gguf` (`38.86 GB`)
  - `DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00005-of-00005.gguf` (`20.93 GB`)
  - `DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf` (`110.60 GB`)
  - `chat_template.jinja` (`17.4 KB`)

## Downloader

`scripts/download_ds41_1214_2bit.py` performs chunked multi-connection resumable downloads (`curl -r` with cached HuggingFace CDN redirects) and verifies every shard against its pinned HuggingFace LFS SHA-256 digest before atomic rename.

## Board Cleanup Snapshot (2026-12-28)

- Retained: `/home/arduino/ventuno-q-qwen4/models/qwen4-stock-packed` (`59 GiB`, all 6 symlinks materialized into real files).
- Freed: `~258 GiB` (removed obliterated/compact/mobiinfer/tarkh/raw shards).
- Free NVMe before download: `365 GiB` on `/dev/nvme0n1p1` (`469 GiB` total).

## Test Milestones

1. Complete and SHA-256 verify all 7 files on VENTUNO Q NVMe.
2. Benchmark 8.62 MB `io_uring O_DIRECT` NVMe read throughput (QD=1..8) and `4×A78C` `IQ1_M/IQ2_XXS/IQ2_XS` single-expert compute.
3. Bring up baseline `deepseek_v41` inference (`llama.cpp` / `--ple`) and record 384E per-layer hit-rate curves at ~950 RAM slots.
4. Evaluate bare-metal dual-chip v75 port (`Q4/Q6 Tile32 DMA` split dense + `Direct FP16 HMX` 20L encoder prefill + piece-wise CPU cold MoE + `SAM/PromptLookup` + ESPA `LSC`).
