# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: check both trial Hessian actions.
import numpy as np
import pytest

from neuron_sim.runtime import layout
from tests.support import fixtures as testing
from neuron_sim.solver.core.solver_common.reference import init_context
from neuron_sim.primitives.support.reference import full_m, mul_m
from neuron_sim.types import make_data_class
from tests.solver.core.test_solver_common import run_wrapper
from tests.constraint.core import test_newton_limit_curvature_reference

limit_problem = test_newton_limit_curvature_reference.limit_problem


@pytest.mark.parametrize('limit_problem', [np.float32], indirect=True)
@pytest.mark.parametrize('count,group', [(1, 1), (7, 1), (129, 2)])
@pytest.mark.parametrize('level', [pytest.param('simulator', marks=pytest.mark.simulator),
                                   pytest.param('compiled', marks=pytest.mark.compiled)])
def test_limit_trials(limit_problem, count, group, level, tmp_path):
    from neuron_sim.solver.newton import newton_limit_trial as trial

    model, source, row = limit_problem
    data = layout._select(source, np.zeros(count, dtype=int), count)
    kernel = trial.build(model, group, row=int(row))
    fields = {key: getattr(data, key) for key in kernel.reads}
    fields.update(active=np.zeros(data.efc_active.shape, np.int32),
                  limit_curvature=np.zeros((count, model.nv, model.nv), np.float32))
    packet = make_data_class(fields)(nenv=count, dtype=np.float32, **fields)
    mass = full_m(model, data)
    lanes = np.arange(count) % 4
    for step, offsets in enumerate(((-2, 3, -2, 3), (3, -2, -6, 6))):
        offset = np.asarray(offsets, np.float32)[lanes]
        qacc = np.empty_like(data.qacc)
        qacc[:, 0] = 1 - step
        qacc[:, 1] = -(data.efc_aref[:, row] + offset)
        ctx = init_context(model, data, qacc)
        assert (ctx.Jaref[:, row] * np.sign(offset) > 1).all()
        np.testing.assert_array_equal(ctx.active[:, row], offset < 0)

        path = tmp_path / str(step)
        path.mkdir()
        packet = run_wrapper(kernel, packet.replace(qacc=qacc), level, path)
        np.testing.assert_array_equal(packet.active, ctx.active)

        nearby = qacc.copy()
        nearby[:, 0] -= 3
        nearby[:, 1] -= 4 * np.sign(offset)
        probe = init_context(model, data, nearby)
        np.testing.assert_array_equal(probe.active, ctx.active)
        delta = nearby - qacc
        predicted = ((mass + packet.limit_curvature) @ delta[..., None])[..., 0]
        reference = mul_m(model, data, delta) - (probe.qfrc_constraint - ctx.qfrc_constraint)
        testing.assert_fields({'qfrc_smooth': predicted}, {'qfrc_smooth': reference}, 'acceleration', dtype=np.float32)
