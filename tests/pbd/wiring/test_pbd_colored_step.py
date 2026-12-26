"""pbd_colored_step as the advance of a mixed plan, against the operator on the start state.

The helpers here build a Sim whose PBD advance is replaced by an operator (the second environment
disabled) and are imported by the other advance tests.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.pbd.core import pbd_step_state as ports
from neuron_sim.sim import Sim
from tests.pbd.core.test_pbd_step_state import MIXED, scene
from tests.pbd.wiring.test_pbd_axial_creep import ENABLED, NENV, rows
from tests.runtime.test_step_extension_behaviour import XML

RIGID = ports.Plan(MIXED.node_id, MIXED.distance, area=MIXED.area, schedule=((('distance', 'area'),),))
COLORS = np.array([0, 1, 2])
INPUTS = dict(colors=COLORS, iterations=3)


def rigid(*families):
    """The scene's node inputs and its ``families`` with zero compliance (all but angle when none are named)."""
    inputs = scene(NENV)
    del inputs['timestep']
    names = families or ('distance', 'area')
    inputs['families'] = {name: (ids, rest, np.zeros_like(soft), valid)
                          for name, (ids, rest, soft, valid) in inputs['families'].items() if name in names}
    return inputs


def advanced(plan, inputs, advance, advance_inputs, carried=None, terms=()):
    """A Sim whose PBD advance is ``advance``; the second environment is disabled."""
    sim = Sim(XML, nenv=NENV, dtype=np.float64)
    sim.attach(ns.pbd.Options(plan, **inputs, terms=terms, carried=carried, advance=advance,
                              advance_inputs=advance_inputs))
    sim.solver('pbd').write(enabled=ENABLED)
    return sim


def start(inputs):
    """Node inputs of the operator for the first step: the bound start state."""
    nodes = {name: inputs[name] for name in ('position', 'velocity', 'acceleration', 'inv_mass', 'valid')}
    return dict(timestep=.5, **nodes)


def check(sim, expected, unchanged):
    """The enabled environment holds ``expected``, the disabled one ``unchanged`` (field -> batch array)."""
    actual = sim.solver('pbd').read(*expected)
    for name, value in expected.items():
        if actual[name].dtype.kind == 'f':
            assert_allclose(actual[name][ENABLED], value[ENABLED], rtol=1e-12, atol=1e-14)
        else:
            assert_array_equal(actual[name][ENABLED], value[ENABLED])
        if name in unchanged:
            assert_array_equal(actual[name][~ENABLED], unchanged[name][~ENABLED])


def colored(inputs, name='pbd_colored_step', **extra):
    """The colored operator on the start state of ``inputs`` over RIGID's distance and area rows."""
    distance, area = inputs['families']['distance'], inputs['families']['area']
    return ops.reference(name)(**start(inputs), endpoints=RIGID.endpoints('distance'), rest_length=distance[1],
                               triangles=RIGID.endpoints('area'), rest_area=area[1], colors=COLORS,
                               constraint_valid=np.concatenate((distance[3], area[3]), axis=1), iterations=3,
                               **extra)


def test_colored_step_is_the_mixed_advance():
    inputs = rigid()
    sim = advanced(RIGID, inputs, 'pbd_colored_step', INPUTS, carried=dict(color_solved=rows([0, 0, 0], bool)))
    sim.step()
    result = colored(inputs)
    check(sim, dict(position=result.position, velocity=result.velocity,
                    distance_multiplier=result.multiplier[:, :2], area_multiplier=result.multiplier[:, 2:],
                    color_solved=result.solved), dict(position=inputs['position'], velocity=inputs['velocity']))
    assert not sim.solver('pbd').read('distance_residual')['distance_residual'].any()


def test_colored_step_refuses_other_plans_and_inputs():
    with pytest.raises(ValueError, match="advance='pbd_colored_step'"):
        advanced(RIGID, rigid(), None, None, terms=('pbd_colored_step',))
    with pytest.raises(ValueError, match='angle'):
        advanced(MIXED, rigid('distance', 'angle', 'area'), 'pbd_colored_step', INPUTS)
    with pytest.raises(ValueError, match='rigidly'):
        inputs = scene(NENV)
        del inputs['timestep']
        del inputs['families']['angle']
        advanced(RIGID, inputs, 'pbd_colored_step', INPUTS)
    with pytest.raises(ValueError, match='inputs: missing'):
        advanced(RIGID, rigid(), 'pbd_colored_step', dict(colors=COLORS))
    frame = ports.Plan(RIGID.node_id, RIGID.distance, mode='frame', iterations=2)
    with pytest.raises(ValueError, match='mode'):
        advanced(frame, rigid('distance'), 'pbd_colored_step', INPUTS)
