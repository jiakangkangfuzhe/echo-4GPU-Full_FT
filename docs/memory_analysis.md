# Memory Analysis

This note summarizes memory-related issues observed during full-parameter fine-tuning and Echo-style training.

## Main Sources of GPU Memory Pressure

- model parameters
- gradients
- optimizer states
- activation memory
- sequence length and batch size
- dual-forward overhead in Echo-style training

## Observations

- Larger `max_length` significantly increases activation memory.
- Echo-style cross-layer injection introduces extra activation memory compared with the baseline FT setting.
- The Echo path may require a second forward pass, which increases both memory pressure and training time.
- ZeRO-3 CPU offload helps reduce GPU memory pressure by offloading parameters and optimizer states, but activation memory remains a major bottleneck.

## Practical Optimization Attempts

- Reduce per-device batch size and increase gradient accumulation to keep the same global batch size.
- Enable DeepSpeed ZeRO-3 CPU offload when GPU memory is insufficient.
- Reduce `max_length` when supervised answer tokens are heavily truncated.
- Enable gradient checkpointing to trade compute for memory.
- Compare peak memory between baseline FT and Echo FT runs.

## What to Report

For each experiment, record:

- model size
- number of GPUs
- per-device batch size
- gradient accumulation steps
- max sequence length
- peak GPU memory
- average step time
- training stability notes
