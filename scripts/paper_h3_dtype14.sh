#!/bin/bash
set -euo pipefail
cd /host/space0/guo-z/tf-ufi/pickup_contact_20261213
source ./pickup_space0.sh && export HOME=$project/h3_deps14/homenew && export PYTHONPATH=$project/h3_deps14/diffusers-f53d552036a0d1bd5570782a39cd40cfabf112bc/src:$project/h3_deps14/pkgs && export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_ALLOC_CONF=expandable_segments:True
test "$(hostname -s)" = gp36
tag="$1"
test "$tag" = p14h || test "$tag" = p14i
if test "$2" = preflight; then
    export CUDA_VISIBLE_DEVICES=''
else
    test "$2" = "${tag}_out"
    exec 9>pipeline_extra.lock
    flock -n 9
    trap 'printf "exit=%s %s\n" "$?" "$(date -Is)"' EXIT
    cards=$(nvidia-smi --query-gpu=index,name,uuid,memory.used,utilization.gpu,temperature.gpu --format=csv,noheader,nounits)
    echo "$cards"
    read -r temp gpu id < <(awk -F, '$2 ~ /NVIDIA A100 80GB PCIe/ && $4+0 < 10 && $5+0 == 0 && $6+0 < 55 {print $6,$1,$3}' <<< "$cards" | sort -n | head -n 1)
    export CUDA_VISIBLE_DEVICES="$id"
    echo "using idle GPU $gpu $id $temp $(date -Is)"
fi
nice -n 12 ionice -c 3 /var/tmp/guo-z_pickup_20261213/venv/bin/python -Bu paper_h3_dtype14.py "$tag" "$2"
