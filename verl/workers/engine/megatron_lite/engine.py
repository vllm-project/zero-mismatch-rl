# Copyright 2026 aoshen02
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Run Nemotron through verl's normal engine and checkpoint transport APIs."""

from contextlib import contextmanager
from dataclasses import fields

import torch
import torch.distributed as dist
from megatron.lite.runtime.backends.mlite.config import MegatronLiteConfig
from megatron.lite.runtime.backends.mlite.runtime import MegatronLiteRuntime
from megatron.lite.runtime.contracts import OptimizerConfig
from megatron.lite.runtime.contracts.loss import LossContext
from vllm.config import CompilationConfig, VllmConfig, set_current_vllm_config
from vllm.distributed import init_distributed_environment, initialize_model_parallel
from vllm.v1.worker.workspace import init_workspace_manager

from verl.utils import tensordict_utils as tu
from verl.workers.engine.base import BaseEngine, BaseEngineCtx, EngineRegistry
from verl.workers.engine.utils import postprocess_batch_func, prepare_micro_batches

from .data import pack_actor_batch, unpack_logprobs


@EngineRegistry.register("language_model", "megatron_lite")
class MegatronLiteEngine(BaseEngine):
    def __init__(self, model_config, engine_config, optimizer_config, checkpoint_config):
        self.model_config = model_config
        self.engine_config = engine_config
        self.optimizer_config = optimizer_config
        self.checkpoint_config = checkpoint_config
        path = model_config.local_path or model_config.path
        self.runtime_config = MegatronLiteConfig.from_dict(path, engine_config.runtime_config)
        parallel = self.runtime_config.parallel
        if parallel.tp != 1 or parallel.cp != 1 or parallel.vpp != 1:
            raise NotImplementedError("Aligned Nemotron engine currently requires TP1/CP1/VPP1")
        if self.runtime_config.model_name not in ("nemotron_h", "glm_loop"):
            raise ValueError("This engine is restricted to the reviewed Nemotron and GLM Loop recipes")
        if not dist.is_initialized():
            raise RuntimeError("TrainingWorker must initialize the distributed environment")
        world, rank = dist.get_world_size(), dist.get_rank()
        if world % parallel.pp:
            raise ValueError("World size is not divisible by pipeline size")
        self.dp_size = world // parallel.pp
        self.dp_rank = rank % self.dp_size
        self.output_rank = rank // self.dp_size == parallel.pp - 1
        names = {f.name for f in fields(OptimizerConfig)}
        opt = {name: getattr(optimizer_config, name) for name in names if hasattr(optimizer_config, name)}
        opt["adam_beta1"], opt["adam_beta2"] = optimizer_config.betas
        self.runtime_config.optimizer = OptimizerConfig(**opt)
        overrides = getattr(optimizer_config, "override_optimizer_config", None)
        if overrides:
            self.runtime_config.optimizer.override_optimizer_config = dict(overrides)
        self.runtime = MegatronLiteRuntime(path, self.runtime_config)
        # Full-weight sync: export this rank's checkpoint-format payload instead of the LoRA adapter.
        self.checkpoint_format = bool((engine_config.runtime_config.get("impl_cfg") or {}).get("full_weight"))
        self.handle = None
        self.mode = None
        # GLM Loop builds the rollout's own VllmConfig and vLLM process state in its protocol.
        self.vllm_config = None
        if self.runtime_config.model_name == "nemotron_h":
            self.vllm_config = VllmConfig(compilation_config=CompilationConfig(custom_ops=["none", "+quant_fp8"]))
            self.vllm_config.kernel_config.moe_backend = "humming"

    def initialize(self):
        if self.handle is not None:
            raise RuntimeError("Repeated reset requires an explicit checkpoint restore")
        if self.vllm_config is None:
            impl_cfg = self.engine_config.runtime_config.get("impl_cfg") or {}
            # The trainer maps the colocated rollout's weights, which exist only after the rollout
            # server launched; verl initializes the workers first, so build on first use.
            self._deferred_build = bool(impl_cfg.get("share_dir"))
            if not self._deferred_build:
                self._build_runtime_model()
            return
        torch.set_default_dtype(torch.bfloat16)
        with set_current_vllm_config(self.vllm_config):
            init_distributed_environment(world_size=dist.get_world_size(), rank=dist.get_rank())
            initialize_model_parallel(1, self.runtime_config.parallel.pp)
            init_workspace_manager(torch.device("cuda", torch.cuda.current_device()))
            self.handle = self.runtime.build_model()
        if (self.handle.dp_size, self.handle.dp_rank) != (self.dp_size, self.dp_rank):
            raise RuntimeError("Runtime and verl data-parallel decomposition differ")

    def _build_runtime_model(self):
        import time

        t0 = time.time()
        self.handle = self.runtime.build_model()
        share = self.handle._extras.get("share_report")
        if share is not None:
            print(f"GLM5_SHARE_REPORT rank={dist.get_rank()} build_s={time.time() - t0:.1f} kind={share.get('kind')} "
                  f"n_shared={share.get('n_shared')} shared_gib={share.get('shared_bytes', 0) / 2**30:.2f} "
                  f"own_bytes={share.get('own_bytes')}", flush=True)
        self.vllm_config = self.handle._extras["vllm_config"]
        if (self.handle.dp_size, self.handle.dp_rank) != (self.dp_size, self.dp_rank):
            raise RuntimeError("Runtime and verl data-parallel decomposition differ")
        pending = getattr(self, "_pending_load", None)
        if pending is not None:
            self._pending_load = None
            self._load_glm_lora(pending)

    def _ensure_built(self):
        if self.handle is None and getattr(self, "_deferred_build", False):
            self._deferred_build = False
            self._build_runtime_model()

    @property
    def is_param_offload_enabled(self):
        return self.engine_config.param_offload

    @property
    def is_optimizer_offload_enabled(self):
        return self.engine_config.optimizer_offload

    @contextmanager
    def _mode(self, mode, **kwargs):
        self._ensure_built()
        if self.handle is None:
            raise RuntimeError("Engine is not initialized")
        runtime_mode = self.runtime.train_mode if mode == "train" else self.runtime.eval_mode
        with BaseEngineCtx(self, mode, **kwargs), runtime_mode(self.handle):
            yield

    def train_mode(self, **kwargs):
        return self._mode("train", **kwargs)

    def eval_mode(self, **kwargs):
        return self._mode("eval", **kwargs)

    def optimizer_zero_grad(self):
        self.runtime.zero_grad(self.handle)

    def optimizer_step(self):
        success, norm, _ = self.runtime.optimizer_step(self.handle)
        if not success:
            raise RuntimeError("Optimizer skipped the policy update")
        return norm

    def lr_scheduler_step(self):
        return self.runtime.lr_scheduler_step(self.handle)

    def forward_backward_batch(self, data, loss_function, forward_only=False):
        self._ensure_built()
        if self.handle is None:
            raise RuntimeError("Engine is not initialized")
        if not forward_only and loss_function is None:
            raise ValueError("Actor training requires the framework loss function")
        group = self.get_data_parallel_group()
        data = data.to(torch.device("cuda", torch.cuda.current_device()))
        if data.is_locked:
            data.unlock_()
        mask = data["response_mask"]
        count = (mask.values() if mask.is_nested else mask).sum().float()
        dist.all_reduce(count, group=group)
        tu.assign_non_tensor(data, batch_num_tokens=count.item(), dp_size=self.dp_size, sp_size=1)
        micro_batches, indices = prepare_micro_batches(data, dp_group=group)
        packed = []
        for micro in micro_batches:
            temperature = torch.as_tensor(tu.get(micro, "temperature", default=1.0)).flatten()
            if not temperature.numel() or not torch.isfinite(temperature).all():
                raise ValueError("Invalid actor temperature")
            if not torch.all(temperature == temperature[0]) or temperature[0] <= 0:
                raise ValueError("Nemotron requires a uniform positive microbatch temperature")
            context = LossContext(
                temperature=float(temperature[0]),
                calculate_entropy=tu.get_non_tensor_data(micro, "calculate_entropy", default=False),
                source_batch=micro,
            )
            packed.append((pack_actor_batch(micro), context))
        results = []

        def loss_callback(output, batch, context):
            model_output = {
                key: unpack_logprobs(output[key], batch) for key in ("log_probs", "entropy") if key in output
            }
            if loss_function is None:
                loss = output["loss"] * 0
                metrics = {}
            else:
                loss, metrics = loss_function(model_output=model_output, data=context.source_batch, dp_group=group)
            results.append(
                {
                    "model_output": {k: v.detach() for k, v in model_output.items()},
                    "loss": float(loss.detach()),
                    "metrics": metrics,
                }
            )
            # The runtime divides by the number of microbatches. verl's loss
            # already normalizes by the global batch, so cancel that division.
            return loss * len(packed), metrics

        with set_current_vllm_config(self.vllm_config):
            self.runtime.forward_backward(
                self.handle,
                packed,
                loss_callback,
                num_microbatches=len(packed),
                forward_only=forward_only,
            )
        return postprocess_batch_func(results, indices, data)

    def get_per_tensor_param(self, layered_summon=False, base_sync_done=False):
        self._ensure_built()
        if self.handle is None:
            raise RuntimeError("Engine is not initialized")
        if layered_summon:
            raise NotImplementedError("Layered weight export is not integrated")
        peft_config = self.handle._extras.get("peft_config")
        if peft_config is not None and not base_sync_done:
            raise NotImplementedError("The LoRA base is frozen and loaded by the rollout at startup")

        def weights():
            with set_current_vllm_config(self.vllm_config):
                yield from self.runtime.export_weights(self.handle, checkpoint_format=self.checkpoint_format)

        return weights(), peft_config

    def served_digests(self, digest):
        """Per-tensor ``digest`` of the trainer's served-form weights under the rollout's names (``P(payload)``)."""
        from megatron.lite.model.glm_loop.vllm.payload import served_digests

        return served_digests(self.handle._extras["model_chunks"][0], digest)

    def base_identity(self):
        """Content identity of the checkpoint ``W_base`` the full-weight export merges from."""
        from megatron.lite.model.glm_loop.vllm.payload import base_identity

        return base_identity(self.handle._extras["model_chunks"][0].base_path)

    def get_data_parallel_size(self):
        return self.dp_size

    def get_data_parallel_rank(self):
        return self.dp_rank

    def get_data_parallel_group(self):
        self._ensure_built()
        if self.handle is None:
            raise RuntimeError("Data-parallel group is unavailable before initialization")
        return self.handle.dp_group

    def is_mp_src_rank_with_outputs(self):
        return self.output_rank

    def to(self, device, model=True, optimizer=True, grad=True):
        if self.handle is None and getattr(self, "_deferred_build", False):
            return  # nothing built yet
        self.runtime.to(self.handle, device, model=model, optimizer=optimizer, grad=grad)

    def save_checkpoint(self, local_path, hdfs_path=None, global_step=0, max_ckpt_to_keep=None, **kwargs):
        if hdfs_path or max_ckpt_to_keep:
            raise NotImplementedError("Remote checkpoint storage/retention is not integrated")
        if self.runtime_config.model_name == "glm_loop":
            self._ensure_built()
            return self._save_glm_lora(local_path, global_step)
        self.runtime.save_checkpoint(self.handle, local_path, global_step=global_step, **kwargs)

    def load_checkpoint(self, local_path, hdfs_path=None, del_local_after_load=False, **kwargs):
        if hdfs_path:
            raise NotImplementedError("Remote checkpoint storage is not integrated")
        if self.runtime_config.model_name == "glm_loop":
            if self.handle is None and getattr(self, "_deferred_build", False):
                self._pending_load = local_path  # applied right after the deferred build
                return None
            return self._load_glm_lora(local_path)
        return self.runtime.load_checkpoint(self.handle, local_path, **kwargs)

    # GLM Loop trains only the LoRA (the frozen base is the rollout's shared weights): the checkpoint is the
    # FP32 adapter masters + the AdamW state, one file per rank (replicated across the DP ranks).
    def _glm_lora_state(self):
        return list(self.handle._model.lora.named_parameters())

    def _glm_opt_names(self, named):
        """Names of the optimizer's parameters in its own order (the positional ids of its state dict)."""
        name_of = {id(q): n for n, q in named}
        return [name_of[id(q)] for g in self.handle._optimizer.optimizer.param_groups for q in g["params"]]

    @staticmethod
    def _glm_state_hash(names, params, optimizer_state, opt_names, opt_steps):
        """sha256 over the masters, every optimizer state entry keyed by its parameter's name (tensors by bytes),
        the param groups (members by name) and the step counter, in a fixed order."""
        import hashlib

        h = hashlib.sha256()

        def feed(x):
            if isinstance(x, torch.Tensor):
                t = x.detach().cpu().contiguous()
                h.update(f"T{t.dtype}{tuple(t.shape)}".encode())
                h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
            elif isinstance(x, dict):
                h.update(b"{")
                for k in sorted(x, key=repr):
                    h.update(repr(k).encode())
                    feed(x[k])
                h.update(b"}")
            elif isinstance(x, (list, tuple)):
                h.update(b"[")
                for v in x:
                    feed(v)
                h.update(b"]")
            else:
                h.update(repr(x).encode())

        by_name = {opt_names[int(i)]: st for i, st in optimizer_state["state"].items()}
        groups = [{**{k: v for k, v in g.items() if k != "params"}, "params": [opt_names[int(i)] for i in g["params"]]}
                  for g in optimizer_state["param_groups"]]
        feed(list(names))
        feed([params[n] for n in names])
        feed(by_name)
        feed(groups)
        feed(int(opt_steps))
        return h.hexdigest()

    def _save_glm_lora(self, local_path, global_step):
        import hashlib
        import os

        named = self._glm_lora_state()
        opt = self.handle._optimizer
        os.makedirs(local_path, exist_ok=True)
        rank = dist.get_rank()
        state = dict(global_step=int(global_step), names=[n for n, _ in named],
                     params={n: q.detach().cpu().clone() for n, q in named},
                     optimizer=opt.optimizer.state_dict(), opt_steps=opt.steps, opt_names=self._glm_opt_names(named))
        if sorted(state["opt_names"]) != sorted(state["names"]):
            raise RuntimeError("GLM Loop optimizer parameters differ from the LoRA masters")
        state["state_hash"] = self._glm_state_hash(state["names"], state["params"], state["optimizer"],
                                                   state["opt_names"], opt.steps)
        print(f"GLM5_STATE_HASH phase=save rank={rank} step={global_step} hash={state['state_hash']}", flush=True)
        path = os.path.join(local_path, f"glm_lora_rank{rank}.pt")
        import time

        for attempt in range(3):
            try:
                torch.save(state, path + ".tmp")
                os.replace(path + ".tmp", path)
                break
            except (OSError, RuntimeError) as e:
                print(f"GLM5_CKPT_SAVE_RETRY rank={rank} attempt={attempt} {e!r}", flush=True)
                if attempt == 2:
                    raise
                time.sleep(30)
        digest = hashlib.sha256()
        for n, q in named:
            digest.update(n.encode())
            digest.update(q.detach().float().contiguous().view(torch.uint8).cpu().numpy().tobytes())
        dist.barrier()
        print(f"GLM5_CKPT_SAVED rank={rank} step={global_step} n={len(named)} opt_steps={opt.steps} "
              f"sha={digest.hexdigest()[:16]} path={path}", flush=True)

    def _load_glm_lora(self, local_path):
        import hashlib
        import os

        rank = dist.get_rank()
        path = os.path.join(local_path, f"glm_lora_rank{rank}.pt")
        state = torch.load(path, map_location="cpu", weights_only=False)
        named = self._glm_lora_state()
        if [n for n, _ in named] != state["names"]:
            raise RuntimeError("GLM Loop LoRA checkpoint parameter names/order differ from the model")
        with torch.no_grad():
            for n, q in named:
                src = state["params"][n]
                if src.shape != q.shape or src.dtype != q.dtype:
                    raise RuntimeError(f"GLM Loop LoRA checkpoint tensor {n} has {src.shape}/{src.dtype}")
                q.copy_(src)
        opt = self.handle._optimizer
        opt_names = self._glm_opt_names(named)
        if "state_hash" in state and "opt_names" not in state:
            raise RuntimeError("GLM Loop LoRA checkpoint has a state hash of an older format; resave it")
        if opt_names != state.get("opt_names", opt_names) or sorted(opt_names) != sorted(state["names"]):
            raise RuntimeError("GLM Loop optimizer parameter order differs from the checkpoint's")
        opt.optimizer.load_state_dict(state["optimizer"])
        opt.steps = int(state["opt_steps"])
        file_hash = self._glm_state_hash(state["names"], state["params"], state["optimizer"],
                                         state.get("opt_names", opt_names), state["opt_steps"])
        live_hash = self._glm_state_hash(state["names"], dict(named), opt.optimizer.state_dict(), opt_names, opt.steps)
        saved_hash = state.get("state_hash")
        ok = live_hash == file_hash and saved_hash in (None, file_hash)
        print(f"GLM5_STATE_HASH phase=load rank={rank} step={state['global_step']} hash={live_hash} "
              f"file={file_hash} saved={saved_hash or 'none'} match={ok}", flush=True)
        if not ok:
            raise RuntimeError("GLM Loop LoRA state after load differs from the checkpoint")
        digest = hashlib.sha256()
        for n, q in named:
            digest.update(n.encode())
            digest.update(q.detach().float().contiguous().view(torch.uint8).cpu().numpy().tobytes())
        n_state = sum(len(v) for v in opt.optimizer.state.values())
        dist.barrier()
        print(f"GLM5_CKPT_LOADED rank={rank} step={state['global_step']} n={len(named)} opt_steps={opt.steps} "
              f"opt_state_entries={n_state} sha={digest.hexdigest()[:16]} path={path}", flush=True)
        return state["global_step"]

    def close(self):
        if self.handle is not None:
            self.runtime.close(self.handle)
            self.handle = None
