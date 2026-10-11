# Qwen reference/control pipeline snapshot

This directory preserves the custom pipeline used by the deployed FoodStateEdit
v7 runtime, copied byte-for-byte on 2026-10-11 from
`/mnt/tmp/guo-z_first_bite_structure_20260930_runtime/vendor/`.

File: `videox_fun/pipeline/pipeline_qwenimage21_reference_control.py`.
It carries the original Qwen-Image/Hugging Face copyright, Apache 2.0 notice,
upstream source URL and the 2026-10-01 experiment-extension notice.
The accompanying license is [LICENSE.VideoX-Fun](LICENSE.VideoX-Fun).

The runtime vendor directory was not a Git checkout, so no upstream commit is
asserted. This is a deployed-file snapshot, not a complete VideoX-Fun distribution.
Place it at the same relative path in a compatible VideoX-Fun runtime.
The model classes, other vendor modules, Python environments and model weights
remain external dependencies; see [demo setup](../../demo/README.md).
The publication manifest records the SHA-256 of these exact bytes.

