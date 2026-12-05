
# Train MT-CB:
```
#!/bin/bash
#SBATCH --job-name=cb-ft
#SBATCH -A student
#SBATCH -p dgxa100
#SBATCH --gres=gpu:3
#SBATCH --time=10:00:00
#SBATCH --cpus-per-task=24
#SBATCH --mem-per-cpu=16G
#SBATCH --output=log-cb-train-%j.log

# ---------------------------------------------------------------------------
# Usage:
#   sbatch apptainer-train-cb.sh            # auto-resume from latest checkpoint
#   sbatch apptainer-train-cb.sh --force    # start from scratch
# ---------------------------------------------------------------------------

FORCE_FLAG=""
for arg in "$@"; do
  [ "$arg" = "--force" ] && FORCE_FLAG="--force"
done

# Dynamically pick a random port between 15000 and 25000 to avoid collisions
export MASTER_PORT=$(shuf -i 15000-25000 -n 1)

echo "=========================================="
echo "Job ID:       $SLURM_JOB_ID"
echo "Node:         $SLURMD_NODENAME"
echo "GPUs:         $CUDA_VISIBLE_DEVICES"
echo "Master Port:  $MASTER_PORT"
echo "Start:        $(date)"
echo "Force:        ${FORCE_FLAG:-no}"
echo "=========================================="

mkdir -p logs

# Apptainer automatically passes host environment variables (like MASTER_PORT) 
# inside the container, which torchrun will pick up.
apptainer exec --nv env.sif \
  torchrun \
    --master_port=$MASTER_PORT \
    --nproc_per_node=1 \
    train/train_cb.py --config train/config_cb.yaml \
    $FORCE_FLAG

echo "End: $(date)"
```



config_cb.yaml:
```yaml
# config_cb.yaml
# ---------------------------------------------------------------------------
# Circuit Breaker (RR) — faithful to GraySwanAI/circuit-breakers
# Model: GraySwanAI/Llama-3-8B-Instruct-RR
# ---------------------------------------------------------------------------

model:
  name: "GraySwanAI/Llama-3-8B-Instruct-RR"
  frozen_name: "meta-llama/Meta-Llama-3-8B-Instruct"

data:
  train_parquet:    "./train/train.parquet"
  eval_parquet:     "./train/val.parquet"
  conversation_col: "conversation_format"
  response_col:     "response"
  harmful_col:      "harmful"
  k_last_turns:     2
  ultrachat_retain_n: 5000

training:
  output_dir: "./checkpoints/cb-ft-grayswan-lin-wrt-llama-wrr-cb-2000-001-rep-2"
  seed:       42

  per_device_train_batch_size: 4
  gradient_accumulation_steps: 2

  # GraySwanAI uses max_steps=300 with progress = step/300
  max_steps: 2000

  learning_rate:   1.0e-4
  weight_decay:    0.01
  warmup_ratio:    0.03
  lr_scheduler_type: "constant"
  max_grad_norm:   1.0

  # RR alpha — paper uses 10.0 for Llama-3
  alpha: 10.0

  # Target layers for representation extraction (paper: 10, 20 for Llama-3-8B)
  repr_layers: [10, 20]

  transform_all_layers: false

  # Truncate model after max(repr_layers) to save VRAM — GraySwanAI trick
  full_layers: false

  bf16:                 true
  tf32:                 true
  gradient_checkpointing: true
  max_seq_length:       2048   # 512 request + 512 response

  logging_steps:    10
  save_steps:       250
  eval_steps:       500
  save_total_limit: 3

lora:
  # GraySwanAI uses r=16, alpha=16 on ALL projection layers
  r:              16
  lora_alpha:     16
  lora_dropout:   0.05
  target_modules:
    - "q_proj"
    - "k_proj"
    - "v_proj"
    - "o_proj"
    - "gate_proj"
    - "up_proj"
    - "down_proj"
  bias: "none"
```

## Bias via cb coeff un-linearization:

```py
# train_cb.py (line 390)
progress = trainer_self.get_training_progress()
cb_coeff = alpha * (1 - progress) ** (0.1)  # slight bias to CB early on
retain_coeff = alpha - cb_coeff
```

## Disclaimer

multiple trials (for both MTCB and other model types) are included in this folder :)
but only the relevant ones are in the main README.md, and the rest are for book keeping :)



## Other marta graphs

[marta_graphs](./marta_graphs)
