#!/bin/bash
set -euo pipefail
source ./pickup_space0.sh
export HOME="$project/runtime_cache/wan22_home"
test ! -L "$HOME" && mkdir -p "$HOME"
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export DIFFSYNTH_SKIP_DOWNLOAD=true DIFFSYNTH_MODEL_BASE_PATH=/host/space0/guo-z/models
tag=p14z
if test "$1" = preflight; then
    export CUDA_VISIBLE_DEVICES=''
else
    test "$1" = p14z_out
    test "$(hostname -s)" = gp41
    exec 9>pipeline_extra.lock
    flock -n 9
    trap 'printf "exit=%s %s\n" "$?" "$(date -Is)"' EXIT
    cards=$(nvidia-smi --query-gpu=index,name,uuid,memory.used,utilization.gpu,temperature.gpu --format=csv,noheader,nounits)
    echo "$cards"
    read -r temp gpu id < <(awk -F, '$2 ~ /NVIDIA A40/ && $4+0 < 10 && $5+0 == 0 && $6+0 < 55 {print $6,$1,$3}' <<< "$cards" | sort -n | head -n 1)
    export CUDA_VISIBLE_DEVICES="$id"
    echo "using idle GPU $gpu $id $temp $(date -Is)"
fi
nice -n 10 ionice -c 3 /host/space0/guo-z/envs/geoedit/bin/python -Bu paper_wan22_14.py "$tag" "$1"
