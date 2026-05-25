#!/usr/bin/env bash
set -e

# Run from the repository root:
# bash scripts/train_baseline_4gpu.sh

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3}
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=offline
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}

MODEL_PATH=${MODEL_PATH:-/path/to/llama3.2-1b}
DATA_DIR=${DATA_DIR:-/path/to/gsm8k}
OUTPUT_DIR=${OUTPUT_DIR:-./outputs/ft_baseline}
LOG_DIR=${LOG_DIR:-./logs}

mkdir -p "${OUTPUT_DIR}" "${LOG_DIR}"

torchrun --standalone --nproc_per_node=4 src/train_echo_full_ft.py   --mode ft   --model_name_or_path "${MODEL_PATH}"   --data_dir "${DATA_DIR}"   --output_dir "${OUTPUT_DIR}"   --num_train_epochs 3   --max_length 512   --per_device_train_batch_size 8   --gradient_accumulation_steps 1   --learning_rate 2e-5   --logging_steps 10   --save_steps 500   --bf16 2>&1 | tee "${LOG_DIR}/ft_baseline.log"
