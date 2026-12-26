# Copyright 2021 DeepMind Technologies Limited
# Copyright 2025 The Newton Developers
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Adapted from https://github.com/google-deepmind/mujoco_warp; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c, mujoco_warp/_src/solver.py (MuJoCo 4.1.0).

import numpy as np

from tests.constraint.core.test_efc_jac import compile_program


def launch(kernel, fields, count, level, folder):
    from tests.support import kernel_contract_checks as _testing

    names = kernel.input_names or kernel.reads
    lanes = np.arange(128 * kernel.G) % len(fields[names[0]])
    args = tuple(np.ascontiguousarray(fields[key][lanes], dtype).reshape(shape) for key, dtype, shape in
                 zip(names, kernel.dtypes, kernel.shapes, strict=True))
    if level == 'simulator':
        with _testing.simulator_only():
            outputs = kernel.simulate_batch(*args)
    else:
        outputs, _, counts = compile_program(kernel, args, folder)
    names = kernel.output_names or kernel.writes
    if not isinstance(outputs, tuple):
        outputs = (outputs,)
    return {key: value.reshape(len(lanes), -1)[:count] for key, value in zip(names, outputs, strict=True)}
