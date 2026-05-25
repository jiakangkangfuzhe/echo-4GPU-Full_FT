# Throughput Analysis

This note summarizes throughput-related issues in 4-GPU full fine-tuning experiments.

## Main Bottlenecks

- dual-forward computation overhead in Echo-style training
- longer sequence length
- gradient accumulation
- distributed synchronization
- CPU offload overhead under ZeRO-3
- dataset/tokenization and dataloader overhead

## Timing Notes

Short runs can be misleading because early steps include initialization, CUDA warmup, data loading, and distributed synchronization overhead. Stable throughput should be estimated from longer runs after warmup.

Recommended metrics:

- average step time
- tokens per second
- samples per second
- peak GPU memory
- GPU utilization
- training loss stability

## Fair Baseline Comparison

The baseline and Echo scripts are configured with the same global batch size:

- Echo: 4 GPUs × 4 per-device batch × 2 gradient accumulation = 32
- Baseline: 4 GPUs × 8 per-device batch × 1 gradient accumulation = 32

This avoids comparing methods under different effective batch sizes.

## Notes on ZeRO-3 CPU Offload

ZeRO-3 CPU offload is mainly a memory-saving strategy. It may reduce OOM risk, but it can slow down training because parameters and optimizer states are moved between CPU and GPU memory.
