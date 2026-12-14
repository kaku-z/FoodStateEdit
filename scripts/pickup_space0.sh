# Source before creating a log or launching Python in this experiment.
set -euo pipefail
umask 077
project=/host/space0/guo-z/tf-ufi/pickup_contact_20261213
test "$(pwd -P)" = "$project"
test "$(findmnt -T "$project" -n -o TARGET)" = /host/space0
cache="$project/runtime_cache"
test ! -L "$cache"
mkdir -p "$cache"
for dir in tmp cuda triton torch inductor xdg hf mpl numba; do
    test ! -L "$cache/$dir"
    mkdir -p "$cache/$dir"
done
export TMPDIR="$cache/tmp" TMP="$cache/tmp" TEMP="$cache/tmp"
export XDG_CACHE_HOME="$cache/xdg" HF_HOME="$cache/hf" TORCH_HOME="$cache/torch"
export TRITON_CACHE_DIR="$cache/triton" CUDA_CACHE_PATH="$cache/cuda" TORCHINDUCTOR_CACHE_DIR="$cache/inductor"
export NUMBA_CACHE_DIR="$cache/numba" MPLCONFIGDIR="$cache/mpl" PYTHONDONTWRITEBYTECODE=1
printf 'experiment=%s cache=%s mount=/host/space0\n' "$project" "$cache"
