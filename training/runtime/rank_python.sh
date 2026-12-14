#!/usr/bin/env bash
set -euo pipefail
# torchrun supplies global RANK before executing this wrapper. Set cache paths
# before importing Python/Torch so no process-local cached setting is stale.
: "${VISUAL_ROUTE_COMPILE_ROOT:?Missing compiler cache root}"
: "${RANK:?Missing global training rank}"
export TORCHINDUCTOR_CACHE_DIR="${VISUAL_ROUTE_COMPILE_ROOT}/r${RANK}/inductor"
export TRITON_CACHE_DIR="${VISUAL_ROUTE_COMPILE_ROOT}/r${RANK}/triton"
export FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED=1
export FLASH_ATTENTION_CUTE_DSL_CACHE_DIR="${VISUAL_ROUTE_COMPILE_ROOT}/r${RANK}/fa4"
mkdir -p "${TORCHINDUCTOR_CACHE_DIR}" "${TRITON_CACHE_DIR}" "${FLASH_ATTENTION_CUTE_DSL_CACHE_DIR}"
exec "${VISUAL_ROUTE_PYTHON:?Missing original Python executable}" "$@"
