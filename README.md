# Echo 4GPU Full Fine-Tuning Practice

A cleaned research-code repository for **Echo-style full-parameter fine-tuning** on LLaMA-series models.

This project focuses on multi-GPU LLM training, Echo-style cross-layer representation injection, answer-only supervised fine-tuning, DeepSpeed/torchrun training, memory analysis, throughput analysis, and troubleshooting for common large-model training issues.
## Related Paper

This repository is related to the following research work:

**Echo: Training-Time Cross-Layer Representation Injection for Parameter-Efficient Fine-Tuning**  
arXiv: https://arxiv.org/abs/2605.08177
## Highlights

- Full-parameter fine-tuning on LLaMA-series models, tested with LLaMA-3.2-1B-style local models.
- Echo-style cross-layer representation injection from deeper source layers into shallow target modules.
- Answer-only SFT masking to avoid supervising prompt tokens.
- Stochastic Echo routing and masked distillation consistency loss.
- 4-GPU training scripts for baseline FT and Echo FT.
- DeepSpeed ZeRO-3 CPU offload configuration for reducing GPU memory pressure.
- Notes for OOM, low throughput, sequence truncation, and evaluation inconsistency.

## Repository Structure

```text
configs/   DeepSpeed configuration files
scripts/   4-GPU training scripts
src/       Core training implementation
docs/      Memory, throughput, evaluation, and troubleshooting notes
results/   Result summary template
```

## Core Implementation

The main implementation is:

```text
src/train_echo_full_ft.py
```

It includes:

- local/HuggingFace GSM8K loading
- answer-only tokenization and label masking
- source-layer hidden-state extraction via forward hooks
- target-layer Echo injection into selected linear modules
- stochastic Echo routing shared across distributed ranks
- masked knowledge-distillation consistency loss
- baseline FT mode and Echo FT mode

## Hardware Setting

The original experiments were conducted on a 4×A100 server. Model weights, private datasets, checkpoints, and server-specific paths are not included in this public release.

## Quick Start

Install dependencies:

```bash
pip install -r requirements.txt
```

Set your local paths:

```bash
export MODEL_PATH=/path/to/llama3.2-1b
export DATA_DIR=/path/to/gsm8k
```

Run Echo full fine-tuning on 4 GPUs:

```bash
bash scripts/train_echo_4gpu.sh
```

Run the baseline full fine-tuning setting:

```bash
bash scripts/train_baseline_4gpu.sh
```

Run Echo full fine-tuning with DeepSpeed ZeRO-3 CPU offload:

```bash
bash scripts/train_echo_4gpu_deepspeed.sh
```

## Training Scripts

Two standard torchrun scripts are provided:

```text
scripts/train_echo_4gpu.sh
scripts/train_baseline_4gpu.sh
```

The Echo script enables cross-layer representation injection, stochastic Echo routing, answer-only supervision, and masked distillation consistency loss. The baseline script uses the same training code with `--mode ft`, disabling the Echo path.

The two scripts use the same global batch size for fair comparison:

- Echo: 4 GPUs × 4 per-device batch × 2 gradient accumulation = 32
- Baseline: 4 GPUs × 8 per-device batch × 1 gradient accumulation = 32

## DeepSpeed ZeRO-3 Configuration

The repository provides a ZeRO-3 CPU offload configuration:

```text
configs/deepspeed_zero3_cpu_offload.json
```

This configuration is designed to reduce GPU memory pressure during full-parameter fine-tuning. It offloads optimizer states and parameters to CPU memory, which helps mitigate CUDA OOM issues but may introduce extra CPU-GPU transfer overhead and slower training.

## Notes

This repository is a cleaned public version of research code. It intentionally excludes:

- model weights
- private datasets
- checkpoints
- server-specific absolute paths
- raw logs
- tokens or API keys

The focus is to demonstrate training logic, multi-GPU scripts, memory/throughput analysis, and troubleshooting practice for LLM training.
