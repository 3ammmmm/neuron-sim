"""mpm_pbd_attachment on the joined mpm-pbd link, against the operator on the state both topics just advanced to."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.errors import OptionsError
from neuron_sim.sim import Sim
from tests.coupling.wiring.test_cloth_pbd_heat import pbd_options, pbd_temperature
from tests.coupling.wiring.test_fem_pbd_binding import DT, NENV
from tests.coupling.wiring.test_mpm_pbd_heat import BINDINGS, WEIGHTS
from tests.coupling.wiring.test_mpm_sph_heat import joined
from tests.mpm.core.test_mpm_step_entry import _scene
from tests.mpm.wiring.test_mpm_volume_projection import XML as FIBER_XML
from tests.pbd.core.test_pbd_step_state import MIXED, scene

CONSTANTS = dict(target_id=np.full((NENV, 1), 40), bindings=np.array([[2]]), weights=np.ones((NENV, 1, 1), np.float32),
                 compliance=np.zeros((NENV, 1), np.float32), constraint_valid=np.ones((NENV, 1), bool), iterations=2)


def test_mpm_pbd_attachment():
    plain = joined(pbd_options(NENV), link=('mpm', 'pbd'))
    tied = joined(pbd_options(NENV), link=('mpm', 'pbd'), terms=(ops.Use('mpm_pbd_attachment', **CONSTANTS),))
    plain.step()
    tied.step()
    frame = plain.solver('mpm').read('particle_position', 'particle_velocity', 'particle_mass', 'particle_valid',
                                     'particle_id')
    pbd = plain.solver('pbd').read('position', 'velocity', 'inv_mass', 'fixed', 'valid')
    mass = frame['particle_mass']
    inverse = np.divide(1, mass, out=np.zeros_like(mass), where=frame['particle_valid'] & (mass > 0))
    node_id = np.broadcast_to(np.arange(pbd['valid'].shape[1]), pbd['valid'].shape).copy()
    expected = ops.reference('mpm_pbd_attachment')(
        DT, frame['particle_position'], frame['particle_velocity'], inverse, frame['particle_valid'],
        frame['particle_id'], pbd['position'].astype(np.float32), pbd['velocity'].astype(np.float32),
        np.where(pbd['fixed'], 0, pbd['inv_mass']).astype(np.float32), pbd['valid'], node_id,
        np.zeros((NENV, 1), np.int64), CONSTANTS['target_id'], CONSTANTS['bindings'], CONSTANTS['weights'],
        CONSTANTS['compliance'], CONSTANTS['constraint_valid'], 2)
    assert not np.array_equal(expected.node_position, pbd['position'])
    actual = tied.solver('mpm').read('particle_position', 'particle_velocity')
    assert_array_equal(actual['particle_position'], expected.particle_position)
    assert_array_equal(actual['particle_velocity'], expected.particle_velocity)
    actual = tied.solver('pbd').read('position', 'velocity')
    assert_array_equal(actual['position'], expected.node_position.astype(pbd['position'].dtype))
    assert_array_equal(actual['velocity'], expected.node_velocity.astype(pbd['velocity'].dtype))


def _fiber_options(sim):
    """The fiber frame of ``tests.mpm.core.test_mpm_step_entry._scene`` as ns.mpm.Options(fibers=True)."""
    _, _, source = _scene(NENV, True)
    layout = ns.mpm.layout(sim)
    state = {}
    for name, shape in layout.shapes.items():
        given = getattr(source, name)
        state[name] = given.astype(layout.dtypes[name]) if given.shape == shape else np.zeros(shape, layout.dtypes[name])
    return ns.mpm.Options(state=state, fibers=True)


@pytest.mark.parametrize('use', [
    ops.Use('mpm_pbd_attachment', **CONSTANTS),
    ops.Use('mpm_pbd_exchange', bindings=BINDINGS, weights=WEIGHTS, compliance=np.zeros((NENV, 1), np.float32))],
    ids=['attachment', 'exchange'])
def test_fiber_advance_is_refused_at_attach(use):
    """The joined terms that write MPM particle fields need the elastic advance; attach refuses fibers."""
    sizes = dict(nparticle=3, grid_shape='3 2 2', nneighbor=8, nplane=1, ngroup=1,
                 fiber_materials='1 0 0 1 1 2 0 1 0 .5 1 4')
    numeric = ''.join(f'<numeric name="mpm_{name}" data="{value}"/>' for name, value in sizes.items())
    sim = Sim(FIBER_XML.format(numeric), nenv=NENV, device='reference')
    with pytest.raises(NotImplementedError, match='fibers=True'):
        sim.attach(_fiber_options(sim), pbd_options(NENV),
                   ns.coupling.Options(ns.coupling.Link('mpm', 'pbd'), terms=(use,)))


def _tied(**changes):
    """The joined mpm-pbd scene with mpm_pbd_attachment, its constants changed by ``changes``."""
    return joined(pbd_options(NENV), link=('mpm', 'pbd'),
                  terms=(ops.Use('mpm_pbd_attachment', **{**CONSTANTS, **changes}),))


@pytest.mark.parametrize('target', [7, -1], ids=['no-particle', 'padding-slot'])
def test_link_without_a_particle_is_refused_at_the_first_step(target):
    """The frame's particles carry particle_id 40 and 19 (the third slot is padding with id -1): a valid link that
    names no active particle would never tie, so the first step refuses it; attach takes it, since a tool or a
    write may still give a particle that id before the first step."""
    target_id = np.full((NENV, 1), 40)
    target_id[-1] = target
    sim = _tied(target_id=target_id)
    with pytest.raises(OptionsError, match=f'link 0 of environment {NENV - 1} names particle_id {target}'):
        sim.step()


def test_link_to_a_particle_given_after_attach_ties():
    """A particle that gets the link's particle_id between attach and the first step (here by a write, as a remesh
    or resample tool would) is the one the link ties; the frame of the first step is checked, not the initial
    one."""
    target_id = np.full((NENV, 1), 40)
    target_id[-1] = 7
    sim = _tied(target_id=target_id)
    ids = sim.solver('mpm').read('particle_id')['particle_id'].copy()
    ids[-1][ids[-1] == 40] = 7
    sim.solver('mpm').write(particle_id=ids)
    sim.step()
    sim.step()


def test_targets_are_checked_once():
    """After the first step, a particle that loses its id leaves the link untied; later steps do not refuse."""
    sim = _tied()
    sim.step()
    ids = sim.solver('mpm').read('particle_id')['particle_id'].copy()
    ids[ids == 40] = 41
    sim.solver('mpm').write(particle_id=ids)
    sim.step()


def test_invalid_link_may_name_no_particle():
    """A link switched off with constraint_valid is not checked."""
    target_id = np.full((NENV, 1), 40)
    target_id[-1] = 7
    valid = np.ones((NENV, 1), bool)
    valid[-1] = False
    sim = _tied(target_id=target_id, constraint_valid=valid)
    sim.step()


def test_other_particle_id_attaches():
    """Every active particle can be named, by its particle_id."""
    _tied(target_id=np.full((NENV, 1), 19)).step()


@pytest.mark.parametrize('bindings, weights', [
    (np.array([[10 ** 6]]), np.ones((NENV, 1, 1), np.float32)),
    (np.array([[-1]]), np.ones((NENV, 1, 1), np.float32)),
    (np.array([[2, 2]]), np.full((NENV, 1, 2), .5, np.float32)),
    (np.array([[2.]]), np.ones((NENV, 1, 1), np.float32))],
    ids=['past-the-nodes', 'negative', 'repeated', 'not-integer'])
def test_bad_bindings_are_refused_at_attach(bindings, weights):
    with pytest.raises(OptionsError, match='bindings must'):
        _tied(bindings=bindings, weights=weights)


@pytest.mark.parametrize('changes, message', [
    (dict(target_id=np.full((NENV, 1), 40.)), 'target_id must be integer'),
    (dict(constraint_valid=np.ones((NENV, 1), np.int32)), 'constraint_valid must be boolean'),
    (dict(target_id=np.full((NENV + 1, 1), 40)), 'must broadcast')],
    ids=['real-target', 'integer-mask', 'wrong-shape'])
def test_bad_link_arrays_are_refused_at_attach(changes, message):
    with pytest.raises(OptionsError, match=message):
        _tied(**changes)


def test_pbd_environment_switched_off_keeps_its_pbd_state():
    """PBD ``enabled`` false in environment 1: its PBD nodes take inverse mass zero and their state stays as it
    was over the step."""
    tied = joined(pbd_options(NENV), link=('mpm', 'pbd'), terms=(ops.Use('mpm_pbd_attachment', **CONSTANTS),))
    enabled = np.ones(NENV, bool)
    enabled[1] = False
    tied.solver('pbd').write(enabled=enabled)
    before = {name: value.copy() for name, value in tied.solver('pbd').read('position', 'velocity').items()}
    tied.step()
    after = tied.solver('pbd').read('position', 'velocity')
    assert_array_equal(after['position'][1], before['position'][1])
    assert_array_equal(after['velocity'][1], before['velocity'][1])


def _pbd(poison):
    """The PBD unit case of ``pbd_options``; ``poison`` puts a NaN on node 2 of environment 1, the node the link
    binds."""
    inputs = scene(NENV, np.float32)
    del inputs['timestep']
    if poison:
        inputs['position'] = inputs['position'].copy()
        inputs['position'][1, 2, 0] = np.nan
    return ns.pbd.Options(MIXED, carried={'thermal_temperature': pbd_temperature(NENV)}, **inputs)


def test_diverged_pbd_row_is_not_tied():
    """A NaN PBD position in environment 1 neither fails the batch nor ties: both sides of that row keep the state
    of the run without the term, and environment 0 is tied as in the run without the NaN."""
    use = ops.Use('mpm_pbd_attachment', **CONSTANTS)
    clean = joined(_pbd(False), link=('mpm', 'pbd'), terms=(use,))
    held = joined(_pbd(True), link=('mpm', 'pbd'), terms=(use,))
    plain = joined(_pbd(True), link=('mpm', 'pbd'))
    for sim in (clean, held, plain):
        sim.step()
    assert np.isnan(held.solver('pbd').read('position')['position'][1]).any()
    for topic, names in (('mpm', ('particle_position', 'particle_velocity')), ('pbd', ('position', 'velocity'))):
        actual, tied, alone = (sim.solver(topic).read(*names) for sim in (held, clean, plain))
        for name in names:
            assert_array_equal(actual[name][0], tied[name][0], err_msg=name)
            assert_array_equal(actual[name][1], alone[name][1], err_msg=name)
    assert not np.array_equal(clean.solver('pbd').read('position')['position'][0],
                              plain.solver('pbd').read('position')['position'][0])
