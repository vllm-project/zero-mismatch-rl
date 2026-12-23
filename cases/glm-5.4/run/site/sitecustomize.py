"""Register vLLM's GlmLoopConfig with transformers' AutoConfig in every process that imports
transformers (driver, Ray workers, vLLM server/engine). transformers has no glm_loop model type."""
import argparse
import importlib.abc
import importlib.util
import os
import sys


def _register():
    from transformers import AutoConfig
    from vllm.transformers_utils.configs import glm_loop as c

    for name, cls in (("glm_loop", c.GlmLoopConfig), ("glm_loop_text", c.GlmLoopTextConfig),
                      ("glm_loop_vision", c.GlmLoopVisionConfig)):
        try:
            AutoConfig.register(name, cls)
        except ValueError:
            pass


class _Hook(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != "transformers":
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        orig = spec.loader.exec_module

        def exec_module(module):
            orig(module)
            try:
                _register()
            except Exception as e:  # never break the importing process
                print(f"[glm5 sitecustomize] glm_loop AutoConfig registration failed: {e!r}", file=sys.stderr)

        spec.loader.exec_module = exec_module
        return spec


if os.environ.get("GLM5_REGISTER_GLM_LOOP") == "1" and "transformers" not in sys.modules:
    sys.meta_path.insert(0, _Hook())

if hasattr(argparse._ActionsContainer, "_check_help"):  # Python >= 3.14 formats every help at add_argument
    _check = argparse._ActionsContainer._check_help

    def _check_help(self, action):
        if action.help is None or isinstance(action.help, str):  # hydra passes an object with only __repr__
            _check(self, action)

    argparse._ActionsContainer._check_help = _check_help
