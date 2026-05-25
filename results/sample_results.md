# Sample Results Template

This file is a template for summarizing cleaned experimental results. Do not include private logs or checkpoints.

| Setting | Model | GPUs | Global Batch Size | Max Length | Notes |
|---|---|---:|---:|---:|---|
| Baseline FT | LLaMA-3.2-1B | 4×A100 | 32 | 512 | full-parameter baseline |
| Echo FT | LLaMA-3.2-1B | 4×A100 | 32 | 512 | Echo-style cross-layer injection |

Recommended metrics to fill after each run:

- final training loss
- peak GPU memory
- average step time
- evaluation accuracy
- representative failure cases
- stability notes
