"""preflight.py <model>: fail before GPU work if this container cannot run the recipe. Prints LEN_TOKENIZER=<n>."""
import importlib
import os
import sys

bad = []
print("PREFLIGHT python", sys.version.split()[0])
staged = {"verl": "VERL_ROOT", "verl_mlite": "MLITE_ROOT", "megatron.lite": "MLITE_ROOT"}
for name in ("torch", "vllm", "triton", "flashinfer", "transformers", "ray", "hydra", "tensordict", "verl",
             "verl_mlite", "megatron.lite", "verl.trainer.main_ppo", "verl.workers.engine_workers",
             "verl.workers.rollout.vllm_rollout.vllm_async_server", "verl_mlite.engine.mlite_engine",
             "megatron.lite.model.glm_loop.vllm.model"):
    try:
        m = importlib.import_module(name)
    except Exception as e:
        bad.append(f"{name}: {type(e).__name__}: {str(e)[:300]}")
        continue
    where = os.path.realpath(getattr(m, "__file__", None) or list(m.__path__)[0])
    print("PREFLIGHT", name, getattr(m, "__version__", "-"), where)
    if name in ("torch", "vllm", "triton", "flashinfer") and where.startswith(os.path.realpath(os.environ["PYDEPS"])):
        bad.append(f"{name} comes from pydeps, not from the image")
    if name in staged and not where.startswith(os.path.realpath(os.environ[staged[name]])):
        bad.append(f"{name} is not the staged tree: {where}")
try:
    from verl.utils import hf_processor, hf_tokenizer
    from verl.workers.rollout.utils import get_vision_placeholder_token_ids

    tokenizer = hf_tokenizer(sys.argv[1], trust_remote_code=True)
    banned = get_vision_placeholder_token_ids(hf_processor(sys.argv[1], trust_remote_code=True))
    if banned:  # the rollout would mask them, the trainer masks only ids >= len(tokenizer)
        bad.append(f"verl would mask vision ids {banned} in the rollout only")
    text = "a b\n\tx = 1\n"
    if tokenizer.decode(tokenizer.encode(text, add_special_tokens=False)) != text:
        bad.append("the tokenizer does not round-trip spaces and newlines")
    print(f"LEN_TOKENIZER={len(tokenizer)}")
except Exception as e:
    bad.append(f"tokenizer: {type(e).__name__}: {str(e)[:300]}")
for b in bad:
    print("PREFLIGHT_BAD", b)
print("PREFLIGHT_OK" if not bad else "PREFLIGHT_FAIL", flush=True)
sys.exit(1 if bad else 0)
