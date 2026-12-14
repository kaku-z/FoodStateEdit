#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
exec 9>pipeline.lock
flock -n 9
trap 'printf "exit=%s %s\n" "$?" "$(date -Is)"' EXIT
test "$(hostname -s)" = gp36
driver="$1"
shift
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
cards=$(nvidia-smi --query-gpu=index,name,uuid,memory.used,utilization.gpu,temperature.gpu --format=csv,noheader,nounits)
echo "$cards"
read -r temp gpu id < <(awk -F, '$2 ~ /NVIDIA A100 80GB PCIe/ && $4+0 < 10 && $5+0 == 0 && $6+0 < 55 {print $6,$1,$3}' <<< "$cards" | sort -n | head -n 1)
export CUDA_VISIBLE_DEVICES="$id"
echo "using idle GPU $gpu $id $temp $(date -Is)"
nice -n 10 ionice -c 3 /host/space0/guo-z/envs/vace-wan21/bin/python -u "$driver" "$@"
