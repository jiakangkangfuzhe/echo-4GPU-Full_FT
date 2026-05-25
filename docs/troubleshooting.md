# Troubleshooting Notes

## CUDA OOM

Possible causes:

- per-device batch size too large
- sequence length too long
- activation memory overhead
- dual-forward Echo path
- insufficient ZeRO/offload configuration

Possible solutions:

- reduce per-device batch size
- increase gradient accumulation to maintain global batch size
- reduce `max_length`
- enable gradient checkpointing
- enable ZeRO-3 CPU offload
- inspect peak memory after warmup steps

## Low Training Throughput

Possible causes:

- dual-forward computation overhead
- CPU offload overhead
- dataloader bottleneck
- excessive logging or saving
- synchronization overhead in distributed training

Possible solutions:

- profile longer stable training windows rather than early warmup steps
- reduce logging frequency
- compare torchrun and DeepSpeed settings
- monitor GPU utilization and CPU usage

## Evaluation Inconsistency

Possible causes:

- inconsistent prompts
- different answer extraction logic
- truncation of supervised answers
- different generation settings

Possible solutions:

- save raw model outputs
- unify prompt templates
- inspect sample-level predictions
- check label masks and supervised token counts

## Sequence Truncation

If the final answer is truncated from the training sequence, the model may receive little or no useful supervision.

Recommended checks:

- log tokenized sequence lengths
- log number of supervised tokens
- filter empty-supervision samples
- compare different `max_length` settings
