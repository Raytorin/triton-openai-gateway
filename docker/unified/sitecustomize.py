# SPDX-License-Identifier: Apache-2.0
"""Give embedded Python a real interpreter for generic multiprocessing workers.

The stub launcher adds this trusted directory before CPython initialization.
Leave backend/model import paths and task policies to their owners.
"""
import multiprocessing
import os
import sys


python = os.environ.get('TRITON_RUNTIME_PYTHON')
if python:
    os.environ.pop('LD_PRELOAD', None)
    sys.executable = python
    multiprocessing.set_executable(python)

if os.environ.get('TRITON_VLLM_STACK_DIR'):
    import importlib.util
    from pathlib import Path

    # Resolve alongside the immutable hook, before a model can change sys.path.
    name = 'vllm_engine_diagnostics'
    path = Path(__file__).resolve().with_name(f'{name}.py')
    spec = importlib.util.spec_from_file_location(name, path)
    diagnostics = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(diagnostics)
    sys.modules[name] = diagnostics
    diagnostics.register_child()
