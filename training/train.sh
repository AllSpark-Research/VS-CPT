#!/usr/bin/env bash
set -euo pipefail
variant="${1:-9b}"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
runtime="$here/runtime"
: "${MODEL:?Set MODEL to the local Qwen3.5 Base model directory}"
[[ -d "$MODEL" ]] || { echo "Model directory missing: $MODEL" >&2; exit 1; }
export VISUAL_ROUTE_RB_DIR="$runtime"
export VISUAL_JS_FAST_RUNTIME="$runtime/$variant"
export VISUAL_JS_TRACE="${VISUAL_JS_TRACE:-0}"
export VISUAL_ROUTE_PYTHON="$(command -v python)"
export PYTHON_EXEC="$runtime/rank_python.sh"
export PYTHONPATH="$runtime:$VISUAL_JS_FAST_RUNTIME${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_ALLOC_CONF=expandable_segments:True
export DATASETS_FEATURES_ALIGN=false
export NNODES="${NNODES:-1}" NODE_RANK="${NODE_RANK:-0}"
export MASTER_PORT="${MASTER_PORT:-29500}"
if (( NNODES > 1 )); then : "${MASTER_ADDR:?Set the master node address}"; fi
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
plugins=()
moe=()
case "$variant" in
    9b)
        export NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
        ep=1
        layers=20
        visual_lr=2e-6
        ;;
    35b)
        export NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
        ep=8
        layers=32
        visual_lr=1e-6
        python -c 'from deep_ep import Buffer; import deep_ep_cpp'
        plugins+=("$VISUAL_JS_FAST_RUNTIME/plugin_deepep.py" "$VISUAL_JS_FAST_RUNTIME/plugin_stream_startup.py")
        moe=(--moe_permute_fusion true --moe_grouped_gemm true --moe_shared_expert_overlap false
             --moe_token_dispatcher_type flex --moe_aux_loss_coeff 1e-3 --moe_expert_capacity_factor 2)
        ;;
    *) echo 'Usage: bash training/train.sh {9b|35b}' >&2; exit 2 ;;
esac
plugins+=("$runtime/plugin_visual_reading_online_js.py")
world=$(( NNODES * NPROC_PER_NODE ))
mbs="${MBS:-1}"
gbs="${GBS:-$(( world * mbs ))}"
if (( world < ep || world % ep || gbs < 1 || mbs < 1 || gbs % (world * mbs) )); then
    echo 'Check world size, expert parallel size and batch sizes.' >&2
    exit 2
fi
export TMPDIR="${TMPDIR:-/tmp}"
run_tmp="$(mktemp -d "${TMPDIR%/}/vscpt.XXXXXXXX")"
export VISUAL_ROUTE_COMPILE_ROOT="${VISUAL_ROUTE_COMPILE_ROOT:-$run_tmp/compile}"
if [[ -z "${TRAIN_DATA:-}" && -z "${VAL_DATA:-}" ]]; then
    python "$here/prepare_toy.py" "$run_tmp/data"
    TRAIN_DATA="$run_tmp/data/train90.jsonl"
    VAL_DATA="$run_tmp/data/val10.jsonl"
fi
: "${TRAIN_DATA:?Supply both TRAIN_DATA and VAL_DATA}"
: "${VAL_DATA:?Supply both TRAIN_DATA and VAL_DATA}"
VISUAL_READING_TRAIN_DATA="$(realpath -e "$TRAIN_DATA")"
VISUAL_READING_VAL_DATA="$(realpath -e "$VAL_DATA")"
export VISUAL_READING_TRAIN_DATA VISUAL_READING_VAL_DATA
exec megatron pt \
    --model "$MODEL" --dataset "$VISUAL_READING_TRAIN_DATA" --val_dataset "$VISUAL_READING_VAL_DATA" \
    --external_plugins "${plugins[@]}" --loss_scale visual_reading_online_js \
    --load_from_cache_file false --add_non_thinking_prefix true --is_binary_loss_scale false \
    --disable_ignore_empty_think true --calculate_per_token_loss true --streaming true \
    --shuffle_buffer_size "${SHUFFLE_BUFFER_SIZE:-100}" --tuner_type full --finetune true \
    --tensor_model_parallel_size 1 --pipeline_model_parallel_size 1 --context_parallel_size 1 \
    --expert_model_parallel_size "$ep" "${moe[@]}" --sequence_parallel false \
    --bf16 true --recompute_granularity full --recompute_method block --recompute_num_layers "$layers" \
    --micro_batch_size "$mbs" --global_batch_size "$gbs" --train_iters "${TRAIN_ITERS:-2}" \
    --freeze_llm false --freeze_vit false --freeze_aligner false \
    --cross_entropy_loss_fusion true --cross_entropy_fusion_impl te \
    --lr 1e-5 --aligner_lr "$visual_lr" --vit_lr "$visual_lr" --lr_warmup_fraction 0.05 --min_lr 1e-6 \
    --output_dir "${OUTPUT_DIR:-$here/../outputs/$variant}" --save_safetensors true \
    --save_steps "${SAVE_STEPS:-2}" --eval_iters "${EVAL_ITERS:-0}" --eval_steps "${EVAL_STEPS:-100}" \
    --max_length "${MAX_LENGTH:-65536}" --max_pixels 1003520 --dataloader_num_workers "${DATALOADER_WORKERS:-1}" \
    --dataloader_prefetch_factor 16 --dataset_num_proc 2 --overlap_grad_reduce true --overlap_param_gather true \
    --use_precision_aware_optimizer true --attention_backend flash --packing "${PACKING:-false}" \
    --padding_free true --report_to tensorboard
