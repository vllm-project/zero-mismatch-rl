# Copyright 2024 Bytedance Ltd. and/or its affiliates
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
import collections
import contextlib
import ctypes
import dataclasses
import functools
import json
import logging
import os
import platform
import re
import signal
import threading
import time
from collections.abc import Mapping
import types
from types import MethodType
from typing import Any, Literal, Optional, get_args

import torch
from vllm.outputs import RequestOutput

from verl.utils.device import get_device_name, is_npu_available
from verl.utils.vllm import TensorLoRARequest, VLLMHijack, resolve_weight_name
from verl.utils.vllm.patch import patch_vllm_moe_model_weight_loader
from verl.utils.vllm.vllm_quant_utils import apply_vllm_quant_patches, is_fp8_model, load_quanted_weights
from verl.workers.rollout.vllm_rollout.weight_update_utils import apply_buffer_updates, split_buffer_updates

try:
    from vllm.distributed.weight_transfer.base import WeightTransferEngine
    from vllm.distributed.weight_transfer.factory import WeightTransferEngineFactory
except ImportError:
    WeightTransferEngine = None

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

# magic numbers that ensure we are using the same LoRA adapter during the rollout and training process
VLLM_LORA_INT_ID = 123
VLLM_LORA_NAME = "123"
VLLM_LORA_PATH = "simon_lora_path"

VLLM_ASCEND_REQUIRED_ENV_VARS = {"VLLM_ALL2ALL_BACKEND": "flashinfer_all2allv", "VLLM_ASCEND_ENABLE_NZ": "0"}


def _resolve_vllm_weight_sync_local_rank(worker_local_rank: int, parallel_config: Any) -> int:
    worker_local_rank = int(worker_local_rank)
    if parallel_config is None:
        return worker_local_rank

    tp_size = max(int(getattr(parallel_config, "tensor_parallel_size", 1) or 1), 1)
    dp_size = int(getattr(parallel_config, "data_parallel_size", 1) or 1)
    dp_local_size = int(getattr(parallel_config, "data_parallel_size_local", 1) or 1)
    if dp_size <= 1 and dp_local_size <= 1:
        return worker_local_rank

    dp_local_rank = getattr(parallel_config, "data_parallel_rank_local", None)
    if dp_local_rank is None:
        dp_rank = getattr(parallel_config, "data_parallel_rank", None)
        if dp_rank is None:
            dp_rank = getattr(parallel_config, "data_parallel_index", None)
        if dp_rank is not None and dp_local_size > 0:
            dp_local_rank = int(dp_rank) % dp_local_size

    if dp_local_rank is None:
        return worker_local_rank

    tp_rank = worker_local_rank % tp_size
    return int(dp_local_rank) * tp_size + tp_rank


def set_death_signal():
    """Kill the current process when the parent process exits."""
    if platform.system() != "Linux":
        return
    libc = ctypes.CDLL("libc.so.6")
    libc.prctl(1, signal.SIGKILL)
    if os.getppid() == 1:
        os.kill(os.getpid(), signal.SIGKILL)


def get_vllm_max_lora_rank(lora_rank: int):
    """
    For vLLM, automatically adjusts the `max_lora_rank` to the nearest allowed value.
    The allowed values are retrieved from vLLM's MaxLoRARanks type definition.
    """
    assert lora_rank > 0, f"lora_rank must be greater than 0, get {lora_rank}"

    try:
        from vllm.config.lora import MaxLoRARanks
    except Exception:
        # FIXME: migrate vllm version https://github.com/vllm-project/vllm/blob/main/vllm/config/lora.py#L25
        MaxLoRARanks = Literal[1, 8, 16, 32, 64, 128, 256, 320, 512]

    vllm_max_lora_ranks = sorted(get_args(MaxLoRARanks))
    if lora_rank > vllm_max_lora_ranks[-1]:
        raise ValueError(f"lora_rank must be less than or equal to {vllm_max_lora_ranks[-1]}, but got {lora_rank}")

    for rank in vllm_max_lora_ranks:
        if lora_rank <= rank:
            return rank


# https://github.com/vllm-project/vllm/issues/13175
def monkey_patch_compute_logits(model, vocab_size: int, banned_token_ids: Optional[list[int]] = None):
    """Mask the tokens the sampler must never pick.

    Beyond the out-of-vocabulary tail, `banned_token_ids` covers tokens that live *inside* the
    vocabulary yet are still illegal to generate: the vision placeholders, which are meaningless
    unless a real image or video sits behind them. See `get_vision_placeholder_token_ids`.
    """
    original_compute_logits = model.compute_logits

    def compute_logits(
        self,
        *args,
        **kwargs,
    ) -> torch.Tensor:
        logits = original_compute_logits(*args, **kwargs)
        logits[..., vocab_size:] = float("-inf")
        if banned_token_ids:
            logits[..., banned_token_ids] = float("-inf")
        return logits

    model.compute_logits = MethodType(compute_logits, model)


class vLLMColocateWorkerExtension:
    """
    The class for vLLM's worker to inherit from, in the colocate setting.
    By defining an extension class, the code can work no matter what is
    the underlying worker class. This way, the code can be compatible
    with both vLLM V0 and V1.
    NOTE: we define this class in a separate module, and the main module
    should pass the full qualified name as `worker_extension_cls` argument.

    Feature support:
    1. LoRA
    2. Online FP8 quantization
    """

    def __new__(cls, **kwargs):
        set_death_signal()

        if os.environ.get("VERL_FULL_DETERMINISM", "0") == "1":
            from verl.workers.engine.utils import enable_full_determinism

            # VERL_SEED is set by vLLMHttpServer.__init__ only when the
            # rollout config has full_determinism=true.  Worker sub-processes
            # inherit their parent's env, so rollout workers will see it but
            # RM workers (whose parent vLLMHttpServer does not set it) won't.
            # If VERL_SEED is missing, skip — RM doesn't need the determinism
            # patch, only rollout does.
            verl_seed = os.environ.get("VERL_SEED")
            if verl_seed is not None:
                enable_full_determinism(seed=int(verl_seed))

        # 1. patch for Lora
        VLLMHijack.hijack()
        vllm_config = kwargs.get("vllm_config")
        # 2. patch online fp8 quant. Some models, including DeepSeek-V4, get
        # fp8 from the HF config rather than an explicit rollout quantization arg.
        if os.environ.get("VERL_VLLM_FP8_QUANT_ENABLED", "0") == "1" or is_fp8_model(vllm_config):
            apply_vllm_quant_patches()
        # 3. patch QAT (compressed-tensors NVFP4) for dynamic weight loading
        quant_config = getattr(vllm_config, "quant_config", None) if vllm_config else None
        _is_qat_model = getattr(quant_config, "quant_format", None) == "nvfp4-pack-quantized"
        _is_modelopt_qat = type(quant_config).__name__ == "ModelOptNvFp4Config"
        if _is_qat_model:
            from verl.utils.qat import apply_qat_patches

            apply_qat_patches()
            logger.info("Applied QAT (compressed-tensors) patches in vLLM worker subprocess")
        elif _is_modelopt_qat:
            from verl.utils.modelopt import apply_modelopt_nvfp4_patches

            apply_modelopt_nvfp4_patches()
            logger.info("Applied ModelOpt NVFP4 patches in vLLM worker subprocess")

        # TODO: For ascend NPU, when the corresponding vllm-ascend version is upgraded to v0.13.0,
        # please remove the VLLM_ASCEND_REQUIRED_ENV_VARS variable replacement action.
        # This is only a fix for vllm version < v0.13.0.
        if is_npu_available:
            for k in VLLM_ASCEND_REQUIRED_ENV_VARS:
                if k not in os.environ:
                    os.environ[k] = VLLM_ASCEND_REQUIRED_ENV_VARS[k]

        instance = super().__new__(cls)
        instance._is_qat_model = _is_qat_model
        instance._is_modelopt_qat = _is_modelopt_qat
        return instance

    def _get_drafter_model(self):
        """Return the drafter's model object, or None if unavailable."""
        drafter = getattr(self.model_runner, "drafter", None)
        return drafter.model if drafter is not None and hasattr(drafter, "model") else None

    def _get_draft_model_config(self):
        """Return the draft model config from speculative_config, or None."""
        spec = self.model_runner.vllm_config.speculative_config
        return spec.draft_model_config if spec is not None and spec.draft_model_config is not None else None

    def _use_mtp_drafter_weight_sync(self):
        """Return whether the vLLM MTP drafter should receive actor weights."""
        spec = self.model_runner.vllm_config.speculative_config
        return spec is not None and spec.method == "mtp" and self._get_drafter_model() is not None

    def _iter_all_models(self):
        """Yield models that need weight updates.

        Only vLLM MTP drafter sync is supported for now. Independent non-MTP
        draft models are not compatible with actor weight loading through this path.
        """
        yield self.model_runner.model
        if self._use_mtp_drafter_weight_sync():
            yield self._get_drafter_model()

    def _iter_all_models_with_config(self):
        """Yield (model, model_config) for models that need post-processing."""
        yield self.model_runner.model, self.model_runner.vllm_config.model_config
        if self._use_mtp_drafter_weight_sync():
            draft_cfg = self._get_draft_model_config()
            if draft_cfg is not None:
                yield self._get_drafter_model(), draft_cfg

    def monkey_patch_model(self, vocab_size: int, banned_token_ids: Optional[list[int]] = None):
        for model in self._iter_all_models():
            # patch compute_logits to avoid sampling OOV and other illegal tokens
            monkey_patch_compute_logits(model, vocab_size, banned_token_ids)
            # patch weight loader to support MoE model
            patch_vllm_moe_model_weight_loader(model)

    def install_dp_dummy_lora_guard(self):
        """An idle DP engine runs ``execute_dummy_batch`` while the others serve requests. vLLM's dummy
        run registers a dummy LoRA and then calls ``remove_all_adapters()``, which drops the synced RL
        adapter on that engine. Keep the registered adapters and re-register them after the dummy batch.
        The extension follows the worker class in the MRO, so the method is shadowed on the instance."""
        import types

        inner = type(self).execute_dummy_batch

        def guarded(this):
            lm = getattr(this.model_runner, "lora_manager", None)
            if lm is None or not lm.list_adapters():
                return inner(this)
            am = lm._adapter_manager
            saved = [am._registered_adapters[i] for i in sorted(lm.list_adapters())]
            try:
                return inner(this)
            finally:
                have = lm.list_adapters()
                for m in saved:
                    if m.id not in have:
                        am.add_adapter(m)

        self.execute_dummy_batch = types.MethodType(guarded, self)
        return True

    def update_weights_from_ipc(self, peft_config: dict = None, base_sync_done=False, use_shm: bool = False):
        """Update the weights of the rollout model."""
        from verl.workers.rollout.vllm_rollout.bucketed_weight_transfer import BucketedWeightReceiver

        if self.device is None:
            # vLLM workers may leave self.device unset on non-CUDA platforms (e.g. NPU);
            # fall back to the worker's local rank on the current accelerator.
            self.device = torch.device(f"{get_device_name()}:{self.local_rank}")

        # =========================== step 1: prepare for weight loading ===========================
        quant_reload_states = None

        # The engine came up on dummy weights, whose init zeroes integer buffers on
        # ROCm -- including the expert-parallel routing maps, which no weight stream
        # restores. Repair them before the reload so the rollout routes correctly.
        if torch.version.hip is not None:
            from verl.utils.vllm.rocm_vllm_moe_expert_map import restore_moe_expert_maps

            for model in self._iter_all_models():
                restore_moe_expert_maps(model)

        if self._is_qat_model:
            # QAT (compressed-tensors): Prepare for weight loading BEFORE receiving any buckets
            from verl.utils.qat import prepare_qat_for_load_weights

            for model in self._iter_all_models():
                prepare_qat_for_load_weights(model, device=self.device)
            logger.info("QAT: prepare_qat_for_load_weights completed")
        elif self._is_modelopt_qat:
            from verl.utils.modelopt.vllm_modelopt_patch import prepare_modelopt_for_weight_reload

            prepare_modelopt_for_weight_reload(self.model_runner.model, device=self.device)
            logger.info("ModelOpt: prepare_modelopt_for_weight_reload completed")
        elif peft_config and base_sync_done:
            # Remove the old LoRA before the new one arrives (applied after is_last below).
            self.remove_lora(VLLM_LORA_INT_ID)
            logger.info("LoRA adapter sync: remove old lora and prepare new lora")
        elif is_fp8_model(self.model_runner.vllm_config):
            from verl.utils.vllm.vllm_quant_utils import prepare_quanted_weights_for_loading

            quant_reload_states = [
                (model, prepare_quanted_weights_for_loading(model)) for model in self._iter_all_models()
            ]
        else:
            # TODO(wuxibin): not need anymore for newer vllm version.
            for model in self._iter_all_models():
                patch_vllm_moe_model_weight_loader(model)

        # =========================== step 2: receive weights and update ===========================
        receiver = BucketedWeightReceiver(
            zmq_handle=self._get_zmq_handle(),
            device=self.device,
            use_shm=use_shm,
        )
        # LoRA adapters need a single complete tensor dict per ``add_lora``, but
        # the bucketed transport may split one across buckets. Accumulate and
        # apply only after ``is_last``; standard base weights load per bucket.
        lora_weights: dict[str, torch.Tensor] | None = {} if (peft_config and base_sync_done) else None

        def on_bucket_received(weights: list[tuple[str, torch.Tensor]], is_last: bool) -> None:
            if lora_weights is not None:
                # Clone: add_lora keeps these past the callback (reused IPC buffer, #6454).
                lora_weights.update((name, tensor.clone()) for name, tensor in weights)
                if not is_last:
                    return
                self._update_weights(
                    list(lora_weights.items()),
                    peft_config=peft_config,
                    base_sync_done=base_sync_done,
                )
                lora_weights.clear()
                return
            self._update_weights(
                weights,
                peft_config=peft_config,
                base_sync_done=base_sync_done,
            )

        receiver.receive_weights(on_bucket_received=on_bucket_received)

        # =========================== step 3: process weights after loading ===========================
        if self._is_qat_model:
            # QAT (compressed-tensors): call process_weights_after_loading AFTER all buckets are received
            from verl.utils.qat import manual_process_weights_after_loading

            for model in self._iter_all_models():
                manual_process_weights_after_loading(model)
            logger.info("QAT: process_weights_after_loading completed")
        elif self._is_modelopt_qat:
            from verl.utils.modelopt.vllm_modelopt_patch import modelopt_process_weights_after_loading

            modelopt_process_weights_after_loading(self.model_runner.model)
            logger.info("ModelOpt QAT: process_weights_after_loading completed")
        elif peft_config and base_sync_done:
            logger.info("LoRA adapter sync, no post-process needed")
        elif is_fp8_model(self.model_runner.vllm_config):
            from verl.utils.vllm.vllm_quant_utils import process_quanted_weights_after_loading

            for model, reload_state in quant_reload_states:
                process_quanted_weights_after_loading(model, reload_state)
        else:
            # Some post-load transforms are non-idempotent; run once after all buckets.
            from vllm.model_executor.model_loader.utils import process_weights_after_loading

            for model, model_config in self._iter_all_models_with_config():
                process_weights_after_loading(model, model_config, self.device)

    def update_checkpoint_weights_from_ipc(self):
        """Full-weight update in checkpoint format (FP8 codes + block scales), through vLLM's weight-update session
        (``start_weight_update`` / ``update_weights`` / ``finish_weight_update``) with the ``verl_ipc`` engine.
        Each rank receives its own tensors from its colocated sender (EP ranks hold different experts). A failure
        raises here and is fatal for the caller (restart the engine)."""
        self.start_weight_update()
        self.update_weights({"zmq_handle": self._get_zmq_handle()})
        self.finish_weight_update()

    def _apply_buffer_updates_all_models(self, buffer_updates, main_named_buffers):
        """Apply buffer updates to the main model and any synced MTP drafter.

        The main model (yielded first) reuses the prebuilt ``named_buffers`` map;
        the drafter builds its own. Returns buffers applied to the main model.
        """
        models = list(self._iter_all_models())
        loaded = apply_buffer_updates(models[0], buffer_updates, named_buffers=main_named_buffers)
        for model in models[1:]:
            apply_buffer_updates(model, buffer_updates)
        return loaded

    def _update_weights(
        self,
        weights: list[tuple[str, torch.Tensor]],
        peft_config: dict,
        base_sync_done: bool,
    ):
        if peft_config and base_sync_done:
            # Clone out of the receiver's reused IPC bucket buffer: add_lora keeps these tensors
            # past this callback, so views into the freed/overwritten buffer crash later (#6454).
            weights = {name: tensor.clone() for name, tensor in weights}
            lora_request = TensorLoRARequest(
                lora_name=VLLM_LORA_NAME,
                lora_int_id=VLLM_LORA_INT_ID,
                lora_path=VLLM_LORA_PATH,
                peft_config=peft_config,
                lora_tensors=weights,
            )
            self.add_lora(lora_request)
            logger.info(f"vLLM load weights, loaded_params: {len(weights)}")
        else:
            param_updates, buffer_updates, named_buffers = split_buffer_updates(self.model_runner.model, weights)
            # Add the FP8 related logic here as sharding manager has been deprecated.
            # Check if FP8 quantization is enabled and apply appropriate weight loading
            if is_fp8_model(self.model_runner.vllm_config):
                logger.info(f"FP8 model detected (async): {self.model_runner.vllm_config.quant_config}")
                # Convert bf16 weights to fp8 format before loading
                loaded_params = load_quanted_weights(param_updates, self.model_runner) if param_updates else []
                # Keep the draft model in sync when present.
                if self._use_mtp_drafter_weight_sync() and param_updates:
                    load_quanted_weights(param_updates, self.model_runner, is_drafter=True)
                loaded_buffers = self._apply_buffer_updates_all_models(buffer_updates, named_buffers)
                logger.info(
                    f"FP8 weights loaded (async), loaded_params: {len(loaded_params)}, loaded_buffers: {loaded_buffers}"
                )
            else:
                if param_updates:
                    for model in self._iter_all_models():
                        if peft_config is None:
                            model.load_weights(param_updates)
                        else:
                            names = {n for n, _ in model.named_parameters(remove_duplicate=False)}
                            names.update(n for n, _ in model.named_buffers())
                            model.load_weights((resolve_weight_name(model, n, names), t) for n, t in param_updates)
                loaded_buffers = self._apply_buffer_updates_all_models(buffer_updates, named_buffers)
                logger.info(
                    f"Loading standard weights (non-FP8, async), "
                    f"loaded_params: {len(param_updates)}, loaded_buffers: {loaded_buffers}"
                )

    def _get_zmq_handle(self) -> str:
        """Get ZMQ handle for communication.

        Uses Ray job id + replica_rank + rollout-local rank to match the sender
        side and avoid cross-job collisions on shared hosts.
        In PD mode, each engine actor's local ranks start at 0; the optional
        VERL_ZMQ_BASE_TRAINER_RANK offset maps them back to trainer ranks.
        """
        replica_rank = os.environ.get("VERL_REPLICA_RANK", "0")
        job_id = os.environ.get("VERL_RAY_JOB_ID", "0")
        vllm_config = getattr(self.model_runner, "vllm_config", None)
        parallel_config = getattr(vllm_config, "parallel_config", None)
        local_rank = _resolve_vllm_weight_sync_local_rank(self.local_rank, parallel_config)
        trainer_rank_base = os.environ.get("VERL_ZMQ_BASE_TRAINER_RANK")
        trainer_rank = int(trainer_rank_base) + local_rank if trainer_rank_base is not None else local_rank
        return f"ipc:///tmp/rl-colocate-zmq-{job_id}-replica-{replica_rank}-rank-{trainer_rank}.sock"


class SuppressSignalInThread:
    def __enter__(self):
        self.original_signal = signal.signal

        def no_op_signal(sig, action):
            if threading.current_thread() is not threading.main_thread():
                print(f"Ignored signal {sig} in thread {threading.current_thread().name}")
                return
            return self.original_signal(sig, action)

        signal.signal = no_op_signal
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        signal.signal = self.original_signal


@functools.lru_cache(maxsize=1)
def _optional_bool_vllm_args() -> set[str]:
    """Find flags whose omitted None default may resolve to True."""
    from vllm.engine.arg_utils import AsyncEngineArgs

    return {f.name for f in dataclasses.fields(AsyncEngineArgs) if set(get_args(f.type)) == {bool, type(None)}}


def build_cli_args_from_config(config: dict[str, Any]) -> list[str]:
    """
    Convert a config dictionary to CLI arguments for vLLM server.

    Handles different value types appropriately:
    - None: skipped
    - bool True: adds '--key'
    - bool False: '--no-key' for optional bool engine args, otherwise skipped
    - list: expands to '--key item1 item2 ...'
    - empty list: skipped (vLLM uses nargs="+" which requires at least one value)
    - dict: JSON serialized
    - other: string converted

    Args:
        config: Dictionary of configuration key-value pairs

    Returns:
        List of CLI argument strings
    """
    cli_args = []
    for k, v in config.items():
        if v is None:
            continue
        if isinstance(v, bool):
            if v:
                cli_args.append(f"--{k}")
            elif k.replace("-", "_") in _optional_bool_vllm_args():
                cli_args.append(f"--no-{k}")
        elif isinstance(v, list):
            if not v:
                # Skip empty lists - vLLM uses nargs="+" which requires at least one value
                continue
            # Lists need to be expanded as multiple separate arguments
            # e.g., --cuda-graph-sizes 1 2 4 8 becomes ['--cuda-graph-sizes', '1', '2', '4', '8']
            cli_args.append(f"--{k}")
            cli_args.extend([str(item) for item in v])
        else:
            cli_args.append(f"--{k}")
            # Use json.dumps for dict to ensure valid JSON format
            cli_args.append(json.dumps(v) if isinstance(v, dict) else str(v))
    return cli_args


def build_mtp_speculative_config(
    method: str, num_speculative_tokens: int, engine_speculative_config: Any = None
) -> dict[str, Any]:
    """Build vLLM's MTP speculative config, applying rollout engine overrides."""
    if engine_speculative_config is None:
        engine_speculative_config = {}
    if isinstance(engine_speculative_config, str):
        engine_speculative_config = json.loads(engine_speculative_config)
    if not isinstance(engine_speculative_config, Mapping):
        raise TypeError("rollout.engine_kwargs.vllm.speculative_config must be a mapping when MTP rollout is enabled")

    return {
        "method": method,
        "num_speculative_tokens": num_speculative_tokens,
        **{key: val for key, val in engine_speculative_config.items() if val is not None},
    }


def extract_prompt_logprobs(output: RequestOutput, num_prompt_logprobs: Optional[int], result_dict: dict[str, list]):
    """Extract prompt log probabilities from generation output."""
    if num_prompt_logprobs is None:
        return

    prompt_logprobs_ls, prompt_ids_ls = [], []
    # NOTE: logprob of first prompt token is None.
    for logprobs_dict in output.prompt_logprobs[1:]:
        if num_prompt_logprobs == 0:
            token_id_str = list(logprobs_dict.keys())[0]
            logprob = logprobs_dict[token_id_str].logprob
            prompt_logprobs_ls.append([logprob])
            prompt_ids_ls.append([int(token_id_str)])
        else:
            prompt_ids = [None] * num_prompt_logprobs
            prompt_logprobs = [None] * num_prompt_logprobs
            # We get either top-k logprobs or top-k plus the sampled logprob (if sampled token is not in top-k)
            assert len(logprobs_dict) in [num_prompt_logprobs, num_prompt_logprobs + 1], len(logprobs_dict)
            for token_id_str, token_logprob in logprobs_dict.items():
                rank = token_logprob.rank
                if rank > num_prompt_logprobs:
                    continue  # the sampled token is not in the top-k
                logprob = token_logprob.logprob
                prompt_ids[rank - 1] = int(token_id_str)
                prompt_logprobs[rank - 1] = logprob
            prompt_logprobs_ls.append(prompt_logprobs)
            prompt_ids_ls.append(prompt_ids)

    # NOTE: pad a dummy prompt logprob for last prompt token.
    prompt_logprobs_ls.append([0.0] * max(num_prompt_logprobs, 1))
    prompt_ids_ls.append([0] * max(num_prompt_logprobs, 1))

    result_dict["prompt_ids"] = prompt_ids_ls
    result_dict["prompt_logprobs"] = prompt_logprobs_ls


@dataclasses.dataclass
class VerlIPCInitInfo:
    pass


@dataclasses.dataclass
class VerlIPCUpdateInfo:
    zmq_handle: str


class VerlIPCWeightTransferEngine(WeightTransferEngine or object):
    """vLLM weight-transfer engine for verl's colocated bucketed CUDA-IPC stream (``weight_transfer_config`` backend
    ``verl_ipc``).

    vLLM picks the reload mode when it loads the model (``VLLM_RELOAD_MODE``). ``direct``: every bucket is written in
    place, and later syncs may use a load plan. ``layerwise`` (models with MegaMoE experts, whose weights live outside
    the module tree): vLLM keeps the tensors of a layer until all of them arrived, so every received tensor is copied
    out of the bucket before it is loaded (the sender reuses the bucket after each reply), and there is no load plan.

    ``update_weights`` loads every bucket into the model and checks the received bytes against the
    sender's manifest; the last bucket stays unanswered until ``finish_weight_update`` has rerun the post-load
    processing and compared every served tensor with the trainer's ``P(payload)`` digests and every Triton MoE
    quant-config scale with its parameter. The verdict then goes back to this rank's sender; a failure also raises.

    Load plan (direct reload only; ``VERL_IPC_LOAD_PLAN``, default on): the first sync loads through
    ``load_weights``; once it has passed every check, its stream (name, dtype, shape per bucket, in order) is
    recorded and the next ``start_weight_update`` traces vLLM's load plan from that record once
    (``plan_loads``, data-free) and every later bucket loads through ``load_planned`` (direct batched copies;
    fallback names still through ``load_weights``, in arrival order). A planned sync must send exactly the recorded
    stream, bucket by bucket: the same (name, dtype, shape) at every position and the same bucket boundaries (so
    fallbacks reach ``load_weights`` in the same order and groups); anything else fails the sync. A sync that fails
    after the plan exists, or a failed planning, drops the plan. A failed sync (planning, receive or finish) leaves
    the model mid-reload, so it is fatal for this engine, as for every verl_ipc update: every later
    ``start_weight_update`` refuses until the engine is restarted.
    ``VERL_SYNC_TIMING=1`` prints a per-sync time split (``GLM5_RECEIVER_TIMING``).
    """

    init_info_cls = VerlIPCInitInfo
    update_info_cls = VerlIPCUpdateInfo
    supports_draft_weight_update = False

    def __init__(self, config, vllm_config, device, model):
        super().__init__(config, vllm_config, device, model)
        self._receiver = None
        self._received = {}
        self._addresses = None
        self._derived = None  # this sync's derived_addresses, taken at its start
        self._syncs = 0
        self._plan = None  # vLLM LoadPlan, from the second sync on
        self._planned = None  # the recorded stream the plan was traced for: one list of (name, dtype, shape) per bucket
        self._direct = None  # whether vLLM reloads this model directly (read at the start of every sync)
        self._stream = []  # this sync's buckets, each a list of (name, dtype, shape), in arrival order
        self._recorded = None  # the stream of the last sync that finished and passed every check, unplanned
        self._no_plan = None  # why the plan was dropped for good
        self._failed = None  # why an earlier sync failed: the engine refuses every later sync
        self._timing = {}
        self._capture = None  # VERL_SYNC_PROFILE: this process's capture of one sync (verl.utils.sync_profile)
        self._steps = count_graph_modes(vllm_config)  # model steps by CUDA graph mode since the last sync, or None

    def init_transfer_engine(self, init_info):
        pass

    def start_weight_update(self):
        from vllm.model_executor.model_loader.reload import start_reload
        from vllm.model_executor.model_loader.reload.direct import reloads_directly

        from verl.utils import sync_profile

        if self._failed is not None:
            raise RuntimeError(f"verl_ipc: an earlier sync failed ({self._failed[:300]}); restart the engine")
        self._window_t0 = time.perf_counter()  # receiver window: this call to the end of the finish (timing only)
        if self._capture is None:
            self._capture = sync_profile.Capture("engine", _dist_rank())
        self._capture.begin(self._syncs)
        from verl.utils.vllm import vllm_fp8_utils

        h2a = vllm_fp8_utils.set_weight_sync_index(self._syncs)
        if self._syncs < 2 or os.environ.get(vllm_fp8_utils._H2A_ENV):
            print(f"GLM5_RECEIVER_SWITCH sync={self._syncs} h2a={int(h2a)}", flush=True)
        self._abandon("a new weight update started before this one finished")
        self._received = {}
        if self._steps is not None:
            print(rollout_path_line(self._syncs, self.vllm_config, self.model, self._steps), flush=True)
            self._steps.clear()
        self._direct = reloads_directly(self.model)
        print(f"GLM5_RELOAD_MODE sync={self._syncs} mode={'direct' if self._direct else 'layerwise'}", flush=True)
        t0 = time.perf_counter()
        with sync_profile.nvtx("engine/addresses"):
            if self._addresses is None:  # the storages the captured graphs read
                self._addresses = tensor_addresses(self.model)
            self._derived = derived_addresses(self.model) if _derived_check_enabled() else None
        t1 = time.perf_counter()
        with sync_profile.nvtx("engine/start_reload"):
            start_reload(self.model)
        t2 = time.perf_counter()
        if (self._direct and self._plan is None and self._recorded and self._no_plan is None
                and os.environ.get("VERL_IPC_LOAD_PLAN", "1") == "1"):
            with sync_profile.nvtx("engine/plan_build"):
                self._build_plan(self._recorded)
        self._stream = []
        self._timing = {"addresses": t1 - t0, "start_reload": t2 - t1, "plan_build": time.perf_counter() - t2}

    def _build_plan(self, stream):
        """Trace the load plan for ``stream`` (the previous sync's record); call right after ``start_reload``."""
        from vllm.distributed.weight_transfer.base import ParamMeta
        from vllm.model_executor.model_loader.reload import plan_loads

        t0 = time.perf_counter()
        flat = [x for bucket in stream for x in bucket]
        try:
            self._plan = plan_loads(self.model, [ParamMeta(n, d, s) for n, d, s in flat])  # refuses duplicates
        except Exception as e:
            self._drop_plan(f"planning failed: {e!r}")
            self._failed = f"planning failed: {e!r}"
            e.add_note("verl_ipc: load planning failed after start_reload; restart the engine")
            raise
        self._planned = [list(bucket) for bucket in stream]
        fallback = [n for n, e in self._plan.entries.items() if e.writes is None]
        print(f"GLM5_RECEIVER_PLAN build_s={time.perf_counter() - t0:.2f} names={len(flat)} buckets={len(stream)} "
              f"fallback={len(fallback)} fallback_names={','.join(fallback[:10]) or '-'}", flush=True)

    def _drop_plan(self, why):
        if self._no_plan is None:
            print(f"GLM5_RECEIVER_PLAN dropped: {why[:500]}", flush=True)
        self._plan, self._planned, self._no_plan = None, None, why

    def _abandon(self, why):
        receiver, self._receiver = self._receiver, None
        if receiver is not None and self._plan is not None:
            self._drop_plan(f"abandoned: {why}")
        if receiver is not None:
            with contextlib.suppress(Exception):  # the old sender may be gone
                receiver.reply({"ok": False, "error": why})

    def receive_weights(self, update_info):
        from verl.workers.rollout.vllm_rollout.bucketed_weight_transfer import (
            BucketedWeightReceiver,
            DigestBatch,
            manifest_hash,
        )

        from vllm.model_executor.model_loader.reload import load_planned

        from verl.utils.sync_profile import nvtx

        timing = self._timing
        clock = time.perf_counter

        def load(weights, is_last):
            with nvtx("engine/bucket"):
                _load(weights, is_last)

        def _load(weights, is_last):
            t0 = clock()
            got = [(n, t.dtype, tuple(t.shape)) for n, t in weights]
            k = len(self._stream)
            self._stream.append(got)
            if self._planned is not None:
                want = self._planned[k] if k < len(self._planned) else None
                if got != want:
                    first = next((i for i, x in enumerate(got) if want is None or i >= len(want) or x != want[i]),
                                 len(got))
                    self._drop_plan(f"sync stream differs from the plan at bucket {k}")
                    raise RuntimeError(f"verl_ipc: bucket {k} differs from the planned stream at position {first} "
                                       f"(got {got[first] if first < len(got) else 'end'}, planned "
                                       f"{want[first] if want is not None and first < len(want) else 'end'}); "
                                       "restart the engine")
            batch = DigestBatch()  # resolved before this bucket is answered: the sender then reuses it
            with nvtx("engine/stream_digest_launch"):
                batch.add_many(weights)  # the bucket's tensors view one buffer: one fused digest launch
            t1 = clock()
            with nvtx("engine/load"):
                if self._plan is not None:
                    load_planned(self.model, self._plan, weights)
                elif self._direct:
                    self.model.load_weights(weights)
                else:  # layerwise reload holds a layer's tensors past this bucket
                    self.model.load_weights([(n, t.clone()) for n, t in weights])
            t2 = clock()
            with nvtx("engine/digest_wait"):
                self._received.update(batch.result())
            t3 = clock()
            for key, dt in (("check", t1 - t0), ("load", t2 - t1), ("digest_wait", t3 - t2)):
                timing[key] = timing.get(key, 0.0) + dt
            timing["buckets"] = timing.get("buckets", 0) + 1
            if is_last and manifest_hash(self._received) != receiver.trailer["manifest"]:
                raise RuntimeError("received bytes differ from the sent payload")

        receiver = BucketedWeightReceiver(zmq_handle=update_info.zmq_handle, device=self.device)
        try:
            receiver.receive_weights(load, defer_last_reply=True)
        except Exception as e:
            if self._plan is not None:
                self._drop_plan(f"receive failed: {e!r}")
            self._failed = f"receive failed: {e!r}"
            if self._capture is not None:
                self._capture.end(False)
            raise
        self._receiver = receiver

    def finish_weight_update(self):
        from vllm.model_executor.model_loader.reload import finish_reload

        from verl.utils.sync_profile import nvtx

        receiver, self._receiver = self._receiver, None
        try:
            if self._planned is not None and receiver is not None and len(self._stream) != len(self._planned):
                msg = (f"verl_ipc: the sync sent {len(self._stream)} of the {len(self._planned)} planned buckets; "
                       "restart the engine")
                self._drop_plan("sync ended early")
                raise RuntimeError(msg)
            t0 = time.perf_counter()
            with nvtx("engine/finish_reload"), _post_load_timing(self.model, self._timing):
                finish_reload(self.model, self.model_config, self.device)
            t1 = time.perf_counter()
            served = receiver.trailer["served"] if receiver is not None else ()
            with nvtx("engine/address_check"):
                moved, moved_buffers, moved_buffer_names = check_addresses(self.model, self._addresses, served)
                if self._derived is not None:
                    check_derived_addresses(self.model, self._derived)
            if receiver is None:  # finish_reload ran (the model is consistent again) but nothing was verified
                raise RuntimeError("verl_ipc: finish without a completed receive; the update is not verified")
            if receiver is not None:
                with nvtx("engine/served_check"):
                    check_no_bucket_alias(self.model, receiver.buffer, served)
                    pairs, moe = check_served_weights(self.model, served)
                t2 = time.perf_counter()
                with nvtx("engine/census"):
                    census = held_minus_served(self.model, served)
                self._syncs += 1
                print(f"GLM5_RECEIVER sync={self._syncs} finish_reload_s={t1 - t0:.2f} served_check_s={t2 - t1:.2f} "
                      f"served={len(served)} addresses={len(self._addresses)} moved={moved} moved_buffers={moved_buffers} "
                      f"moved_buffer_names={','.join(moved_buffer_names) or '-'} moe_pairs={pairs} "
                      f"moe_modules={moe} mega_modules={len(mega_experts(self.model))} "
                      f"held_minus_served={json.dumps(census, sort_keys=True)}", flush=True)
                if os.environ.get("VERL_SYNC_TIMING") == "1":
                    t3 = time.perf_counter()
                    self._timing.update(finish_reload=t1 - t0, served_check=t2 - t1, census=t3 - t2,
                                        planned=self._plan is not None,
                                        window=t3 - getattr(self, "_window_t0", t3))
                    print(f"GLM5_RECEIVER_TIMING sync={self._syncs} {json.dumps(self._timing, sort_keys=True)}",
                          flush=True)
        except Exception as e:
            if self._plan is not None:
                self._drop_plan(f"finish failed: {e!r}")
            self._failed = f"finish failed: {e!r}"
            if receiver is not None:
                with contextlib.suppress(Exception):  # keep the update error
                    receiver.reply({"ok": False, "error": repr(e)[:2000]})
            if self._capture is not None:
                self._capture.end(False)
            raise
        if self._plan is None:
            self._recorded = self._stream  # planned from at the next start (a failed or abandoned sync never is)
        if receiver is not None:
            with nvtx("engine/reply"):
                receiver.reply({"ok": True, "error": ""})
        if self._capture is not None:
            self._capture.end(True)

    def shutdown(self):
        self._abandon("the weight transfer engine shut down")


def _dist_rank():
    return torch.distributed.get_rank() if torch.distributed.is_initialized() else None


@contextlib.contextmanager
def _post_load_timing(model, out):
    """With ``VERL_SYNC_TIMING=1``: host time of every quant method's ``process_weights_after_loading`` during the
    block, summed by method class into ``out["post_load"]`` (asynchronous GPU work lands in whichever later call
    waits for it; the block's wall time is the finish_reload total). With ``VERL_SYNC_PROFILE``: each call is an
    NVTX range named by its method class."""
    from verl.utils import sync_profile

    timing, profile = os.environ.get("VERL_SYNC_TIMING") == "1", sync_profile.target() is not None
    if not timing and not profile:
        yield
        return
    from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase

    sums, patched = (out.setdefault("post_load", {}) if timing else {}), []
    for module in model.modules():
        qm = getattr(module, "quant_method", None)
        if isinstance(qm, QuantizeMethodBase) and "process_weights_after_loading" not in qm.__dict__:
            key, fn = type(qm).__name__, qm.process_weights_after_loading

            def timed(layer, _fn=fn, _key=key):
                t0 = time.perf_counter()
                try:
                    with sync_profile.nvtx(f"post_load/{_key}"):
                        return _fn(layer)
                finally:
                    sums[_key] = sums.get(_key, 0.0) + time.perf_counter() - t0

            qm.process_weights_after_loading = timed
            patched.append(qm)
    try:
        yield
    finally:
        for qm in patched:
            del qm.process_weights_after_loading


def count_graph_modes(vllm_config):
    """Counter of this worker's real model steps by CUDA graph mode (FULL / PIECEWISE / NONE), or None unless
    ``cudagraph_metrics`` is on: only then does the model runner describe each step."""
    if not getattr(getattr(vllm_config, "observability_config", None), "cudagraph_metrics", False):
        return None
    from vllm.v1.worker.gpu import model_runner

    steps, describe = collections.Counter(), model_runner.make_cudagraph_stats

    def counted(batch_desc, num_tokens):
        stat = describe(batch_desc, num_tokens)
        steps[stat.runtime_mode] += 1
        return stat

    model_runner.make_cudagraph_stats = counted
    return steps


def rollout_path_line(sync, vllm_config, model, steps):
    """What this worker ran since the previous sync, read from the live process: batch invariance, graphs, MoE."""
    import vllm.envs as envs
    from vllm.compilation.counter import compilation_counter

    parallel, cache = vllm_config.parallel_config, vllm_config.cache_config
    return (f"GLM5_ROLLOUT_PATH sync={sync} rank={parallel.data_parallel_rank} "
            f"bi={int(bool(envs.VLLM_BATCH_INVARIANT))} eager={int(bool(vllm_config.model_config.enforce_eager))} "
            f"captured={compilation_counter.num_cudagraph_captured} "
            + " ".join(f"{m.lower()}={steps[m]}" for m in ("FULL", "PIECEWISE", "NONE"))
            + f" moe={vllm_config.kernel_config.moe_backend} mega_modules={len(mega_experts(model))} "
            f"ep={int(bool(parallel.enable_expert_parallel))} dp={parallel.data_parallel_size} "
            f"kv={cache.cache_dtype}")


def mega_experts(model):
    """name -> MegaMoE experts of every MoE that runs them. vLLM keeps the module outside the module tree, so
    ``named_parameters`` misses its weights; a MoE shared by several layers is listed once, under its first name."""
    out = {}
    for name, module in model.named_modules():
        mega = getattr(getattr(module, "_glm_loop_ep_mega", None), "mega", None)
        if mega is not None:
            out[f"{name}.mega_experts"] = mega
    return out


def _mega_tensors(model, kind):
    """``named_parameters`` / ``named_buffers`` (``kind``) of every MegaMoE module, under the model's names."""
    return [(f"{prefix}.{n}", t) for prefix, mega in mega_experts(model).items() for n, t in getattr(mega, kind)()]


def _held_tensors(model):
    """Every parameter and buffer the model reads, the MegaMoE ones included."""
    return [*model.named_parameters(remove_duplicate=False), *model.named_buffers(remove_duplicate=False),
            *_mega_tensors(model, "named_parameters"), *_mega_tensors(model, "named_buffers")]


def check_no_bucket_alias(model, bucket, served=()):
    """Raise if a model tensor (parameter, buffer, or a served tensor held as an attribute) still lives in the
    transfer bucket (a loader kept the received tensor instead of copying it): the sender reuses the bucket."""
    lo = bucket.untyped_storage().data_ptr()
    hi = lo + bucket.untyped_storage().nbytes()
    held = _held_tensors(model)
    held += [(n, t) for n in served if isinstance(t := _attribute(model, n), torch.Tensor)]
    alias = [n for n, t in held if t.device == bucket.device and lo <= t.untyped_storage().data_ptr() < hi]
    if alias:
        raise RuntimeError(f"model tensors alias the transfer bucket: {alias[:3]}")


def _attribute(model, name):
    obj = model
    for part in name.split("."):
        obj = getattr(obj, part, None)
        if obj is None:
            return None
    return obj


def check_served_weights(model, served):
    """Raise unless every served tensor equals the trainer's ``P(payload)`` digest and every Triton MoE quant-config
    scale equals the parameter it is built from."""
    from verl.workers.rollout.vllm_rollout.bucketed_weight_transfer import DigestBatch

    held = dict(_held_tensors(model))
    for name in served:
        if name not in held and isinstance(t := _attribute(model, name), torch.Tensor):
            held[name] = t  # a weight-derived tensor the model keeps as a plain attribute (e.g. a fused copy)
    missing = [n for n in served if n not in held]
    batch = DigestBatch()
    for n in served:
        if n in held:
            batch.add(n, held[n])
    got = batch.result()
    diff = [n for n, d in served.items() if n in held and got[n] != d]
    if missing or diff:
        raise RuntimeError(
            f"post-load bytes differ from the trainer's P(payload): missing {missing[:3]}, differ {len(diff)} {diff[:3]}"
        )
    stale, pairs, moe = [], 0, 0
    for name, module in model.named_modules():
        moe += hasattr(module, "w13_weight_scale_inv")
        cfg = getattr(getattr(module, "quant_method", None), "moe_quant_config", None)
        for desc, param in (("_w1", "w13_weight_scale_inv"), ("_w2", "w2_weight_scale_inv")):
            t = getattr(getattr(cfg, desc, None), "scale", None)
            if t is not None and hasattr(module, param):
                pairs += 1
                if not torch.equal(t, getattr(module, param)):
                    stale.append(f"{name}.{desc}")
    if stale:
        raise RuntimeError(f"MoE quant-config scales differ from their parameters: {stale[:3]}")
    return pairs, moe


_HEAD_WEIGHTS = ("W_UK_T", "W_UV")


def tensor_addresses(model):
    """name -> (strict, data_ptr, stride, storage offset). Strict (captured graphs read them as weights): every
    parameter (the MegaMoE experts' included), the attribute-held MLA head weights and the Triton-MoE quant-config
    scales. Buffers are recorded non-strict."""
    out = {}
    for n, t in [*model.named_parameters(remove_duplicate=False), *_mega_tensors(model, "named_parameters")]:
        out[n] = (True, t)
    for n, t in [*model.named_buffers(remove_duplicate=False), *_mega_tensors(model, "named_buffers")]:
        out.setdefault(n, (False, t))
    for name, module in model.named_modules(remove_duplicate=False):
        prefix = f"{name}." if name else ""
        for attr in _HEAD_WEIGHTS:
            if isinstance(t := getattr(module, attr, None), torch.Tensor):
                out[prefix + attr] = (True, t)
        cfg = getattr(getattr(module, "quant_method", None), "moe_quant_config", None)
        for desc in ("_w1", "_w2"):
            if isinstance(t := getattr(getattr(cfg, desc, None), "scale", None), torch.Tensor):
                out[f"{prefix}moe_quant_config.{desc}.scale"] = (True, t)
    return {n: (strict, t.data_ptr(), tuple(t.stride()), t.storage_offset()) for n, (strict, t) in out.items()}


def check_addresses(model, before, served=()):
    """Raise if a strict tensor (strict before or after, or a served name) changed address, stride or offset,
    appeared or disappeared; return the counts of moved strict and non-strict entries and the first moved non-strict
    names."""
    now = tensor_addresses(model)
    moved = sorted(n for n in before.keys() | now.keys() if before.get(n) != now.get(n))
    strict = [n for n in moved if n in served or any(x is not None and x[0] for x in (before.get(n), now.get(n)))]
    if strict:
        raise RuntimeError(f"{len(strict)} model tensors changed address after the weight update: {strict[:3]}")
    other = [n for n in moved if n not in strict]
    return len(strict), len(other), other[:5]


_DERIVED_SKIP = (type, str, bytes, int, float, bool, complex, torch.device, torch.dtype, torch.nn.Module,
                 types.FunctionType, types.MethodType, types.BuiltinFunctionType, types.ModuleType, functools.partial)


def _derived_check_enabled() -> bool:
    return os.environ.get("VERL_DERIVED_ADDRESS_CHECK", "1") == "1"


def derived_addresses(model, depth=3):
    """name -> (data_ptr, stride, storage offset) of every tensor on the model's device type that a module holds
    outside its parameters and buffers: plain attributes, and tensors inside the plain objects, dicts, lists and
    tuples it holds (``depth`` levels). These are the weight-derived tensors post-load processing builds and captured
    CUDA graphs read without the model registering them (e.g. the head-MMA FP8 weights and scales a GLM Loop
    ``kv_b_proj`` caches in ``__dict__``). Taken at the start of every update and compared at its finish: no forward
    runs in between, so only post-load processing can move them."""
    dev = next((p.device.type for p in model.parameters()), "cpu")
    out, seen = {}, set()

    def visit(name, obj, left):
        if isinstance(obj, torch.Tensor):
            if obj.device.type == dev and id(obj) not in seen:
                seen.add(id(obj))
                out[name] = (obj.data_ptr(), tuple(obj.stride()), obj.storage_offset())
            return
        if left == 0 or obj is None or isinstance(obj, _DERIVED_SKIP) or id(obj) in seen:
            return
        seen.add(id(obj))
        if isinstance(obj, Mapping):
            items = obj.items()
        elif isinstance(obj, (list, tuple)):
            items = enumerate(obj)
        elif hasattr(obj, "__dict__"):
            items = vars(obj).items()
        else:
            return
        for k, v in list(items):
            visit(f"{name}.{k}", v, left - 1)

    for mname, module in model.named_modules(remove_duplicate=False):
        prefix = f"{mname}." if mname else ""
        for k, v in vars(module).items():
            if k in ("_parameters", "_buffers", "_modules") or k.endswith("_hooks") or k.endswith("_pre_hooks"):
                continue
            visit(prefix + k, v, depth)
    return out


def check_derived_addresses(model, before):
    """Raise if a tensor of ``derived_addresses`` taken at the start of the update changed address, stride or offset,
    or is gone: a captured graph still reads the old storage. New ones are allowed (built on first use)."""
    now = derived_addresses(model)
    bad = sorted(n for n, a in before.items() if now.get(n) != a)
    if bad:
        raise RuntimeError(f"{len(bad)} weight-derived tensors changed address or vanished in the weight update "
                           f"(captured graphs read the old storage): {bad[:3]}")
    return len(now)


def held_minus_served(model, served):
    """Count by class the engine tensors the trainer's ``P(payload)`` digests do not cover."""
    held = {n for n, _ in _held_tensors(model)}
    for name, module in model.named_modules(remove_duplicate=False):
        for attr in _HEAD_WEIGHTS:
            if isinstance(getattr(module, attr, None), torch.Tensor):
                held.add(f"{name}.{attr}" if name else attr)
    classes = (("vision", re.compile(r"(^|\.)visual\.")), ("rotary", re.compile(r"rotary_emb|cos_sin")),
               ("head_weight", re.compile(r"\.(W_UK_T|W_UV)$")), ("expert_map", re.compile(r"expert_map|expert_mask")))
    out = {}
    for n in sorted(held - set(served)):
        kind = next((k for k, rx in classes if rx.search(n)), "other")
        out[kind] = out.get(kind, 0) + 1
        if kind == "other" and out[kind] <= 20:
            out.setdefault("other_names", []).append(n)
    return out


if WeightTransferEngine is not None:
    with contextlib.suppress(ValueError):  # registered once per process
        WeightTransferEngineFactory.register_engine("verl_ipc", VerlIPCWeightTransferEngine)
