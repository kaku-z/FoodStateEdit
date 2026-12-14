#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source ./pickup_space0.sh
test "$(hostname -s)" = gp36
trap 'printf "exit=%s %s\n" "$?" "$(date -Is)"' EXIT
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
exec 9>pipeline.lock
flock -n 9
cards=$(nvidia-smi --query-gpu=index,name,uuid,memory.used,utilization.gpu,temperature.gpu --format=csv,noheader,nounits)
echo "$cards"
read -r temp gpu id < <(awk -F, '$2 ~ /NVIDIA A100 80GB PCIe/ && $4+0 < 10 && $5+0 == 0 && $6+0 < 55 {print $6,$1,$3}' <<< "$cards" | sort -n | head -n 1)
export CUDA_VISIBLE_DEVICES="$id"
echo "using idle GPU $gpu $id $temp $(date -Is)"
nice -n 12 ionice -c 3 /home/yanai-lab/guo-z/.conda/envs/sam3_env/bin/python -Bu "$@"
