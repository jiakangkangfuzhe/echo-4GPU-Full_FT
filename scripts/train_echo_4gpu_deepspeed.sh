#!/usr/bin/env bash
set -e

# Run from the repository root:
# bash scripts/train_echo_4gpu_deepspeed.sh

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3}
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=offline
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}

MODEL_PATH=${MODEL_PATH:-/path/to/llama3.2-1b}
DATA_DIR=${DATA_DIR:-/path/to/gsm8k}
OUTPUT_DIR=${OUTPUT_DIR:-./outputs/echo_ft_zero3}
LOG_DIR=${LOG_DIR:-./logs}
DEEPSPEED_CONFIG=${DEEPSPEED_CONFIG:-configs/deepspeed_zero3_cpu_offload.json}

mkdir -p "${OUTPUT_DIR}" "${LOG_DIR}"

torchrun --standalone --nproc_per_node=4 src/train_echo_full_ft.py   --mode echo   --deepspeed "${DEEPSPEED_CONFIG}"   --model_name_or_path "${MODEL_PATH}"   --data_dir "${DATA_DIR}"   --output_dir "${OUTPUT_DIR}"   --num_train_epochs 3   --max_length 512   --per_device_train_batch_size 2   --gradient_accumulation_steps 4   --learning_rate 2e-5   --target_layers 4,5,6,7   --source_layers=-8,-7,-6,-5   --target_modules v_proj   --echo_bottleneck_r 64   --echo_scale 1.0   --echo_gate_bias -4.0   --p_echo_start 1.0   --p_echo_end 0.1   --kd_lambda 1.0   --kd_T 2.0   --logging_steps 10   --save_steps 500   --bf16   --gradient_checkpointing 2>&1 | tee "${LOG_DIR}/echo_ft_zero3.log"
