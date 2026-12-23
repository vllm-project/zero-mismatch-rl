#!/bin/bash
# Run once per node, inside the container. STEPS RL steps = STEPS + 1 weight syncs.
#   NNODES nodes x 4 GPUs, DP = EP = 4 x NNODES, DAPO-Math-17K, 32 prompts x 8 samples
# env: W54 TAG NODE_RANK NNODES IP (this node's address, reachable from the others) MODEL TRAIN_JSONL VAL_JSONL
#      [STEPS=100] [RESP=2560] [UTIL=0.5] [MBT=8192] [MIN_LONG=2048] [SAVE_FREQ] [CKPT] [RESUME_FROM DIGEST_TAG] [TIMEOUT s]
# Node 0 runs the Ray head, the driver and the verdict; the others are Ray workers until node 0 writes head_done.
set -uo pipefail
: "${TAG:?}" "${NODE_RANK:?}" "${NNODES:?}" "${IP:?}"
cd "$(dirname "$0")" && RUN=$PWD && . ./env.sh
STEPS=${STEPS:-100} EP=$((4 * NNODES))
MODEL=${MODEL:-/model} UTIL=${UTIL:-0.5} MBT=${MBT:-8192} BS=32 N=8 RESP=${RESP:-2560} LR=1e-5 SEQS=256
L=$W54/runs/$TAG; HF=$L/head_ip; DONE=$L/head_done
mkdir -p $L/dump
if [ "$NODE_RANK" = 0 ]; then
  [ ! -e $L/P.log ] || { echo "TAG $TAG was already used: $L"; exit 2; }
  exec > >(tee $L/P.log) 2>&1
else
  exec > >(tee $L/node$NODE_RANK.log) 2>&1
fi
export GLM5_DUMP_DIR=$L/dump GLM5_DUMP_LOSS_PT=0
# every Ray worker sees all GPUs and picks its own: symmetric memory (MegaMoE) rejects ranks with equal device indices
export RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1
# weight digests on the GPU, keyed per run (when resuming, DIGEST_TAG is the first segment's TAG: the first sync is
# compared with its saved payload ID); every process of the run must agree
export VERL_WEIGHT_DIGEST=${VERL_WEIGHT_DIGEST:-gpu} VERL_WEIGHT_DIGEST_KEY=0x$(printf %s "${DIGEST_TAG:-$TAG}" | sha256sum | cut -c1-15)
export VERL_WEIGHT_SYNC_TIMEOUT_S=3600 VLLM_LOGGING_LEVEL=INFO
IFN=$(python3 -c "import psutil,sys; print(next(k for k,v in psutil.net_if_addrs().items() if any(a.address==sys.argv[1] for a in v)))" $IP) \
  || { echo "no interface has $IP"; exit 2; }
export NCCL_SOCKET_IFNAME=$IFN GLOO_SOCKET_IFNAME=$IFN
echo "NODE $NODE_RANK $(hostname) ip=$IP if=$IFN"
for v in NCCL_GRAPH_REGISTER NCCL_LOCAL_REGISTER NCCL_NVLS_ENABLE NCCL_MNNVL_ENABLE NCCL_CUMEM_ENABLE VLLM_BATCH_INVARIANT VLLM_RELOAD_MODE VERL_WEIGHT_DIGEST; do
  echo "RUN_ENV node=$NODE_RANK $v=${!v-unset}"
done
ray() { python3 -m ray.scripts.scripts "$@"; }
RAYPID=
stop_ray() {  # only the session started below
  [ -n "$RAYPID" ] || return 0
  kill -TERM $RAYPID 2>/dev/null
  for _ in $(seq 30); do kill -0 $RAYPID 2>/dev/null || break; sleep 1; done
  kill -KILL -- -$RAYPID 2>/dev/null
}
PRUNER=
finish() { [ "$NODE_RANK" != 0 ] || touch $DONE; stop_ray; [ -z "$PRUNER" ] || kill $PRUNER 2>/dev/null; }
trap finish EXIT
start_ray() { setsid python3 -m ray.scripts.scripts start --block --node-ip-address=$IP --num-gpus=4 "$@" > $L/ray$NODE_RANK.log 2>&1 & RAYPID=$!; }

prune_ckpt() {  # node-local checkpoints: drop this run's older ones once a newer one is bound to its passed sync
  while sleep 20; do
    n=$(for d in "$CKPT"/global_step_*; do
          [ "$(grep -ls '"payload"' $d/actor/full_weight_rank*.json 2>/dev/null | wc -l)" = 4 ] && echo ${d##*_}; done | sort -n | tail -1)
    [ -n "$n" ] || continue
    for d in "$CKPT"/global_step_*; do [ ${d##*_} -lt $n ] && rm -rf "$d" && echo "CKPT_PRUNED node=$NODE_RANK ${d##*/}"; done
    echo "$n" > $L/ckpt_node$NODE_RANK
  done
}
if [ "${CKPT_LOCAL:-0}" = 1 ]; then : "${CKPT:?}"; mkdir -p "$CKPT"; prune_ckpt & PRUNER=$!; fi

if [ "$NODE_RANK" != 0 ]; then
  for _ in $(seq 900); do [ -s $HF ] && break; [ -e $DONE ] && exit 5; sleep 2; done
  [ -s $HF ] || { echo "NODE $NODE_RANK no head ip"; exit 5; }
  start_ray --address=$(cat $HF):6379
  while [ ! -e $DONE ]; do
    kill -0 $RAYPID 2>/dev/null || { echo "RAYLET_DIED node=$NODE_RANK"; tail -20 $L/ray$NODE_RANK.log; exit 8; }
    sleep 5
  done
  echo "RAY_WORKER_EXIT node=$NODE_RANK"
  exit 0
fi

rm -f $HF $DONE
python3 $RUN/preflight.py $MODEL > $L/preflight.log 2>&1 || { cat $L/preflight.log; echo "RECIPE_RC=3"; exit 3; }
cat $L/preflight.log
VOCAB=$(sed -n 's/^LEN_TOKENIZER=//p' $L/preflight.log)
python3 $RUN/make_data.py ${TRAIN_JSONL:?} ${VAL_JSONL:?} $L/data || { echo "RECIPE_RC=4"; exit 4; }
start_ray --head --port=6379 --include-dashboard=false
n=0
for _ in $(seq 180); do
  kill -0 $RAYPID 2>/dev/null || { echo "RAYLET_DIED node=0"; tail -20 $L/ray0.log; echo "RECIPE_RC=8"; exit 8; }
  [ -s $HF ] || { ray status --address=$IP:6379 > /dev/null 2>&1 && echo $IP > $HF.tmp && mv $HF.tmp $HF; }
  n=$(python3 -c "import ray;ray.init(address='$IP:6379',logging_level='ERROR');print(int(ray.cluster_resources().get('GPU',0)))" 2>/dev/null | tail -1)
  [ "$n" = $EP ] && break
  sleep 5
done
echo "RAY_GPUS=$n"
[ "$n" = $EP ] || { echo "RECIPE_RC=7"; exit 7; }
export RAY_ADDRESS=$IP:6379
echo "RUN_CFG tag=$TAG steps=$STEPS ranks=$EP batch=$((BS * N)) util=$UTIL mbt=$MBT vocab=$VOCAB"
A=actor_rollout_ref
RESUME=(trainer.resume_mode=disable) FIRST=0
if [ -n "${RESUME_FROM:-}" ]; then  # .../global_step_N
  FIRST=${RESUME_FROM##*global_step_}
  RESUME=(trainer.resume_mode=resume_path trainer.resume_from_path=$RESUME_FROM)
fi
echo "RUN_SEGMENT first=$FIRST last=$STEPS save_freq=${SAVE_FREQ:--1}"
cd /tmp
timeout -k 60 ${TIMEOUT:-10800} python3 -u -m verl.trainer.main_ppo 'hydra.searchpath=[pkg://verl_mlite.config,pkg://glm5cfg]' \
 algorithm.adv_estimator=grpo algorithm.use_kl_in_reward=False algorithm.norm_adv_by_std_in_grpo=True \
 algorithm.rollout_correction.bypass_mode=True \
 data.train_files=$L/data/train.parquet data.val_files=$L/data/val.parquet data.train_batch_size=$BS \
 data.prompt_key=prompt data.max_prompt_length=${PROMPT:-768} data.max_response_length=$RESP data.filter_overlong_prompts=True \
 data.truncation=error data.dataloader_num_workers=0 data.shuffle=False data.return_raw_chat=True \
 $A.model.path=$MODEL $A.model.trust_remote_code=True $A.model.use_remove_padding=True \
 $A.model.lora_rank=32 $A.model.lora_alpha=64 ++$A.model.lora.merge=True \
 "$A.model.target_modules=[q_a_proj,kv_a_proj_with_mqa,q_b_proj,kv_b_proj,o_proj,gate_proj,up_proj,down_proj]" \
 actor@$A.actor=glm_mlite_actor $A.actor.optim.lr=$LR $A.actor.optim.weight_decay=0.1 \
 $A.actor.optim.clip_grad=1.0 "$A.actor.optim.betas=[0.9,0.98]" \
 $A.actor.engine.ep=$EP $A.actor.engine.impl_cfg.base_path=$MODEL $A.actor.engine.impl_cfg.rollout_vocab_size=$VOCAB \
 $A.actor.ppo_mini_batch_size=$BS $A.actor.use_dynamic_bsz=True $A.actor.ppo_max_token_len_per_gpu=16384 \
 $A.actor.use_kl_loss=False $A.actor.clip_ratio_low=0.2 $A.actor.clip_ratio_high=0.28 $A.actor.entropy_coeff=0 \
 $A.actor.loss_agg_mode=token-mean $A.actor.ppo_epochs=1 $A.actor.shuffle=False \
 $A.rollout.name=vllm $A.rollout.mode=async $A.rollout.tensor_model_parallel_size=1 \
 $A.rollout.data_parallel_size=$EP $A.rollout.expert_parallel_size=$EP \
 $A.rollout.gpu_memory_utilization=$UTIL $A.rollout.n=$N $A.rollout.calculate_log_probs=True \
 $A.rollout.log_prob_use_dynamic_bsz=True $A.rollout.log_prob_max_token_len_per_gpu=16384 \
 $A.rollout.prompt_length=${PROMPT:-768} $A.rollout.response_length=$RESP $A.rollout.max_model_len=8192 \
 $A.rollout.max_num_seqs=$SEQS $A.rollout.max_num_batched_tokens=$MBT \
 $A.rollout.temperature=1.0 $A.rollout.top_p=1.0 $A.rollout.top_k=-1 \
 $A.rollout.free_cache_engine=True $A.rollout.disable_log_stats=False $A.rollout.enforce_eager=False \
 $A.rollout.load_format=auto $A.rollout.logprobs_mode=raw_logprobs \
 $A.rollout.checkpoint_engine.backend=naive $A.rollout.checkpoint_engine.update_weights_bucket_megabytes=2048 \
 "+$A.rollout.engine_kwargs.vllm.weight_transfer_config={backend:verl_ipc}" \
 +$A.rollout.engine_kwargs.vllm.kv_cache_dtype=fp8_ds_mla \
 +$A.rollout.engine_kwargs.vllm.language_model_only=True \
 "+$A.rollout.engine_kwargs.vllm.limit_mm_per_prompt={image:0,video:0}" \
 +$A.rollout.engine_kwargs.vllm.cudagraph_metrics=True \
 "+$A.rollout.engine_kwargs.vllm.attention_config={sparse_mla_force_mqa:true}" \
 "+$A.rollout.engine_kwargs.vllm.kernel_config={sparse_indexer_topk_backend:auto,moe_backend:deep_gemm_mega_moe}" \
 trainer.use_v1=False critic.enable=False trainer.balance_batch=True 'trainer.logger=[console]' \
 trainer.project_name=glm5 trainer.experiment_name=$TAG trainer.n_gpus_per_node=4 trainer.nnodes=$NNODES \
 trainer.save_freq=${SAVE_FREQ:--1} trainer.test_freq=-1 trainer.val_before_train=False trainer.total_training_steps=$STEPS \
 trainer.total_epochs=1 trainer.default_local_dir=${CKPT:-$L/ckpt} "${RESUME[@]}" \
 ray_kwargs.ray_init.num_cpus=null 2>&1 | python3 -u -c "
import sys, time
for line in sys.stdin.buffer:
    sys.stdout.buffer.write(f'T={time.time():.1f} '.encode() + line)
    sys.stdout.buffer.flush()
"
rc=${PIPESTATUS[0]}
echo "RECIPE_RC=$rc"
sleep 2
python3 $RUN/verdict.py --logs $L --steps $STEPS --ranks $EP --batch $((BS * N)) --min-long ${MIN_LONG:-2048} --first $FIRST --out $L/verdict.json
v=$?
echo "MAIN_RC recipe=$rc verdict=$v"
[ $rc = 0 ] && [ $v = 0 ]
