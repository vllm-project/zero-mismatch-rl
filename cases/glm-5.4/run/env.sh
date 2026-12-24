# Sourced in the container by every entry script. W54 is the working directory shared by all nodes.
export W54=${W54:?}
export VERL_ROOT=${VERL_ROOT:-$W54/verl} MLITE_ROOT=${MLITE_ROOT:-$W54/mlite} PYDEPS=${PYDEPS:-$W54/pydeps}
RUN=${RUN:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
LITE=$MLITE_ROOT/experimental/lite
export PYTHONPATH=$RUN/cfg:$RUN/site:$VERL_ROOT:$MLITE_ROOT:$LITE:$LITE/examples/verl:$PYDEPS
SITE=$(python3 -S -c 'import sys; print(f"/usr/local/lib/python{sys.version_info[0]}.{sys.version_info[1]}/dist-packages")')
export VLLM_BATCH_INVARIANT=1 VLLM_ALLOW_INSECURE_SERIALIZATION=1 GLM5_REGISTER_GLM_LOOP=1 VLLM_ENFORCE_STRICT_TOOL_CALLING=0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export VLLM_ENGINE_READY_TIMEOUT_S=3600 MLITE_GLM_DEQ_CACHE=0 MLITE_GLM_OFFLOAD_CKPT=1 OMP_NUM_THREADS=8
LOC=${LOC:-/tmp/glm54-cache}; mkdir -p $LOC/home $LOC/triton $LOC/inductor $LOC/vllm $LOC/xdg
export HOME=$LOC/home XDG_CACHE_HOME=$LOC/xdg TRITON_CACHE_DIR=$LOC/triton TORCHINDUCTOR_CACHE_DIR=$LOC/inductor VLLM_CACHE_ROOT=$LOC/vllm
# engine and trainer must assemble the same PTX with the same ptxas
PTXAS=$SITE/triton/backends/nvidia/bin/ptxas-blackwell
if [ -x $PTXAS ]; then export TRITON_PTXAS_BLACKWELL_PATH=$PTXAS; else echo "ENV_WARN no $PTXAS"; fi
export NCCL_MNNVL_ENABLE=1 NCCL_CUMEM_ENABLE=1 NCCL_SOCKET_FAMILY=AF_INET
export RAY_DEDUP_LOGS=0 RAY_memory_usage_threshold=1.0 RAY_USAGE_STATS_ENABLED=0
export RAY_health_check_period_ms=5000 RAY_health_check_timeout_ms=30000 RAY_health_check_failure_threshold=60 RAY_gcs_rpc_server_reconnect_timeout_s=600
export MLITE_GLM_HEAD_BWD_CHUNK=256 MLITE_SENDER_PREFETCH=0 MLITE_PREFETCH_TIMING=1
# MegaMoE weights live outside the module tree, so vLLM reloads the model layerwise and no load plan applies
export VLLM_RELOAD_MODE=layerwise VERL_IPC_PERSISTENT_BUCKET=1 VERL_SYNC_TIMING=1
unset MLITE_EXPORT_LOAD_PLAN VERL_ROLLOUT_SHARE_WEIGHTS_DIR
