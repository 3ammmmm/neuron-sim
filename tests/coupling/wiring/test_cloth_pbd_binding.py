"""cloth_pbd_binding as the step of the cloth-pbd link, against the operator on the link's arrays."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.coupling.deformable.cloth_pbd_binding.reference import Surface
from neuron_sim.sim import Sim
from tests.cloth.wiring.case import DT, XML

NENV = 2
BINDINGS = np.array([[[0, 1, 2], [0, 1, 2]], [[1, 2, 3], [1, 2, 0]]])
WEIGHTS = np.broadcast_to(np.array([.25, .25, .5], np.float32), (NENV, 2, 2, 3)).copy()


def surface(rng, count):
    return dict(position=rng.uniform(-1, 1, (NENV, count, 3)).astype(np.float32),
                velocity=rng.uniform(-.5, .5, (NENV, count, 3)).astype(np.float32),
                inv_mass=np.ones((NENV, count), np.float32), valid=np.ones((NENV, count), bool))


def arrays():
    """The link arrays: a four-node cloth with a fixed node, a three-node PBD set and two bindings."""
    rng = np.random.default_rng(17)
    cloth, pbd = surface(rng, 4), surface(rng, 3)
    cloth['inv_mass'][:, 0] = 0
    return dict(cloth=cloth, pbd=pbd, bindings=BINDINGS, weights=WEIGHTS,
                rest_gap=np.zeros((NENV, 2, 3), np.float32), compliance=np.array([[0, .001]] * NENV, np.float32),
                constraint_valid=np.ones((NENV, 2), bool), iterations=2)


def test_link_kinds():
    assert ns.coupling.Link('cloth', 'pbd').joined
    assert ns.coupling.Link('cloth', 'pbd').pair == ('pbd', 'cloth')
    stepped = ns.coupling.Link('pbd', 'cloth', **arrays())
    assert not stepped.joined and stepped.pair == ('cloth', 'pbd')


def test_cloth_pbd_binding_step():
    given = arrays()
    sim = Sim(XML, NENV, 'reference')
    sim.attach(ns.coupling.Options(ns.coupling.Link('cloth', 'pbd', **given)))
    sim.step()
    state = sim.solver('coupling').read()
    expected = ops.reference('cloth_pbd_binding')(
        np.float32(DT), Surface(**given['cloth']), Surface(**given['pbd']), BINDINGS, WEIGHTS, given['rest_gap'],
        given['compliance'], given['constraint_valid'], iterations=2)
    assert not np.array_equal(expected.pbd.position, given['pbd']['position'])
    for side, step in (('cloth', expected.cloth), ('pbd', expected.pbd)):
        for name in ('position', 'velocity', 'reaction'):
            assert_array_equal(state[f'{side}_{name}'], getattr(step, name))
    assert_array_equal(state['binding_multiplier'], expected.multiplier)
    assert_array_equal(state['binding_no_response'], expected.no_response)


DEVICES = ['reference', pytest.param('simulator', marks=pytest.mark.simulator)]
GOOD, BAD = 0, 1
# the poisoned field of environment BAD: (link state field, node, value)
POISONS = {'cloth position': ('cloth_position', 1, np.nan), 'pbd velocity': ('pbd_velocity', 2, np.inf),
           'pbd inverse mass': ('pbd_inv_mass', 0, np.nan), 'cloth inverse mass': ('cloth_inv_mass', 2, np.inf)}


def _attached(device):
    sim = Sim(XML, NENV, device)
    sim.attach(ns.coupling.Options(ns.coupling.Link('cloth', 'pbd', **arrays())))
    return sim, sim.solver('coupling')


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('poison', sorted(POISONS))
def test_diverged_row_is_held(device, poison):
    """A NaN or an Inf on a valid node of environment BAD (a position, a velocity or an inverse mass) neither stops
    the batch nor spreads through the bindings: the row keeps its nodes and binding outputs, the other row steps as
    it would without it, diverged() names the row on both devices and Sim.reset recovers it."""
    name, node, value = POISONS[poison]
    sim, handle = _attached(device)
    clean, _ = _attached(device)
    field = handle.read(name)[name]
    field[(BAD, node) if field.ndim == 2 else (BAD, node, 0)] = value
    handle.write(**{name: field})
    assert_array_equal(handle.diverged(), [False, True])
    held = handle.read()
    sim.step()
    clean.step()
    state, expected = handle.read(), clean.solver('coupling').read()
    for key, current in state.items():
        assert_array_equal(current[BAD], held[key][BAD], err_msg=key)
        assert_array_equal(current[GOOD], expected[key][GOOD], err_msg=key)
    assert not np.array_equal(expected['pbd_position'][BAD], held['pbd_position'][BAD])
    assert_array_equal(handle.diverged(), [False, True])
    sim.reset([BAD])
    assert not handle.diverged().any()
    sim.step()
    assert all(np.isfinite(current).all() for current in handle.read().values() if current.dtype.kind == 'f')


def test_diverged_multiplier():
    """A non-finite kept multiplier on a valid binding names the row; one on a disabled binding does not."""
    sim, handle = _attached('reference')
    multiplier = handle.read('binding_multiplier')['binding_multiplier']
    valid = handle.read('binding_constraint_valid')['binding_constraint_valid']
    valid[BAD, 1] = False
    multiplier[BAD, 1, 0] = np.nan
    handle.write(binding_multiplier=multiplier, binding_constraint_valid=valid)
    assert_array_equal(handle.diverged(), [False, False])
    multiplier[GOOD, 0, 2] = np.inf
    handle.write(binding_multiplier=multiplier)
    assert_array_equal(handle.diverged(), [True, False])


@pytest.mark.parametrize('device', DEVICES)
def test_every_row_diverged(device):
    sim, handle = _attached(device)
    position = handle.read('cloth_position')['cloth_position']
    position[:, 1, 0] = np.nan
    handle.write(cloth_position=position)
    held = handle.read()
    sim.step()
    for key, current in handle.read().items():
        assert_array_equal(current, held[key], err_msg=key)
    assert handle.diverged().all()
