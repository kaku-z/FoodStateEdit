#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source ./pickup_space0.sh
test "$(hostname -s)" = gp36
trap 'printf "exit=%s %s\n" "$?" "$(date -Is)"' EXIT
runtime=/var/tmp/guo-z_pickup_20261213
sdk=/host/space0/guo-z/vendor/LTX-2_20261113/packages
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$sdk/ltx-core/src:$sdk/ltx-pipelines/src"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if [ "$3" = preflight ]; then
    export CUDA_VISIBLE_DEVICES=''
else
    exec 9>pipeline.lock
    flock -n 9
    cards=$(nvidia-smi --query-gpu=index,name,uuid,memory.used,utilization.gpu,temperature.gpu --format=csv,noheader,nounits)
    echo "$cards"
    read -r temp gpu id < <(awk -F, '$2 ~ /NVIDIA A100 80GB PCIe/ && $4+0 < 10 && $5+0 == 0 && $6+0 < 55 {print $6,$1,$3}' <<< "$cards" | sort -n | head -n 1)
    export CUDA_VISIBLE_DEVICES="$id"
    echo "using idle GPU $gpu $id $temp $(date -Is)"
fi
nice -n 12 ionice -c 3 "$runtime/venv/bin/python" -u "$@"
