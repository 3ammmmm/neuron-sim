"""Whole Trainium steps with convex meshes and height-field terrain.

The scenes of tests/contact/core/test_mesh_terrain_step.py (a gripper with 24-vertex finger meshes, a box,
a mesh and a capsule on a 17 x 21 random field, and the shipped convex asset) run on the chip with whole-step
fusion on, for 1 and 129 environments:

- one step agrees with the host reference: contacts row by row at the kernel tolerance, qpos and qvel to
  rtol 1e-3, atol 1e-4;
- 50 more steps keep every read value finite;
- every step runs as the fused step or the fused groups, never as separate segments, and every launch of
  every step executes on the chip.
"""

import numpy as np
import pytest

from neuron_sim.runtime import launcher, plan
from tests.contact.core.test_mesh_terrain_step import (SCENES, check_start, compare_step, read_step, scene,
                                                       start)

pytestmark = pytest.mark.chip

STEPS = 50
FINITE = ('qpos', 'qvel', 'qacc', 'time', 'ncon', 'contact_cand', 'contact_geom', 'contact_dist', 'contact_pos',
          'contact_frame')


@pytest.fixture(autouse=True)
def fused():
    with plan.fused():
        yield


def check_route(nstep):
    """The last Sim.step ran nstep steps as fused programs, and every launch of every step ran on the chip."""
    run = launcher.last_run()
    assert run is not None and run['nstep'] == nstep, run
    assert run.get('path') in ('step', 'groups'), f"path {run.get('path')!r}: {run.get('fallback_reason')}"
    assert run['execution'] == 'chip', [(step['segment'], step['execution']) for step in run['steps']]
    assert run['steps'] and len(run['steps']) % nstep == 0, len(run['steps'])
    for step in run['steps']:
        assert step['execution'] == 'chip', step['segment']
        launches = step.get('launches', ())
        assert launches, step['segment']
        assert all(launch['executed'] == 'chip' for launch in launches), (
            step['segment'], [(launch['kernel'], launch['executed']) for launch in launches])


@pytest.mark.parametrize('nenv', [1, 129])
@pytest.mark.parametrize('name', SCENES)
def test_step(name, nenv):
    source, mjm, qpos = scene(name, nenv)
    reference = start(source, nenv, 'cpu', qpos)
    reference.step()
    want = read_step(reference)
    check_start(name, mjm, want)

    sim = start(source, nenv, 'trainium', qpos)
    sim.step()
    check_route(1)
    compare_step(read_step(sim), want)

    sim.step(STEPS)
    check_route(STEPS)
    values = sim.read(*FINITE)
    for field, value in values.items():
        assert value.shape[0] == nenv, field
        assert np.all(np.isfinite(value)), field
