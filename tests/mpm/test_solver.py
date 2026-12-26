"""The option glue of ``ns.mpm.Solver``: every step option names its glue, and a step row whose glue has constants
is refused with the ``ns.ops.Use`` call that selects it."""

import re

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim.mpm import solver as mpm_solver
from neuron_sim.runtime import attach

OPERATORS = ns.mpm.Solver.OPERATORS
GLUE = ns.mpm.Solver.OPTION_GLUE
STEP_ROWS = sorted(name for name, row in OPERATORS.items() if row.mode == 'step' and row.option in GLUE)
WITH_CONSTANTS = [name for name in STEP_ROWS if mpm_solver.INSERTS[name].CONSTANTS]


def _value(row):
    """The operator name the row's option value selects: the value, or the one name of a sequence option."""
    if isinstance(row.value, tuple):
        assert len(row.value) == 1
        return row.value[0]
    return row.value


def test_option_glue_covers_every_selectable_step_option():
    assert set(GLUE) == {*mpm_solver.DEFAULTS, *mpm_solver.SEQUENCES}
    for name in STEP_ROWS:
        row = OPERATORS[name]
        assert _value(row) == name
        assert GLUE[row.option][name] is mpm_solver.INSERTS[name]
    assert sorted(mpm_solver.INSERTS) == STEP_ROWS
    assert sum(len(table) for table in GLUE.values()) == len(mpm_solver.INSERTS)


def test_every_step_row_with_constants_is_counted():
    assert len(WITH_CONSTANTS) == 31


@pytest.mark.parametrize('name', WITH_CONSTANTS)
def test_step_row_refusal_names_the_use_call(name):
    row = OPERATORS[name]
    constants = ', '.join(f'{constant}=...' for constant in mpm_solver.INSERTS[name].CONSTANTS)
    call = f'ns.ops.Use({name!r}, {constants})'
    if row.option in mpm_solver.SEQUENCES:
        call = f'({call},)'
    with pytest.raises(ValueError, match=re.escape(f'Options({row.option}={call})')):
        attach.resolve('mpm', OPERATORS, (name,), GLUE)


@pytest.mark.parametrize('name', ['mpm_fluid_stress', 'mpm_viscous_stress', 'mpm_affine_transfer'])
def test_step_row_without_constants_keeps_the_bare_name(name):
    row = OPERATORS[name]
    with pytest.raises(ValueError, match=re.escape(f'Options({row.option}={row.value!r})')):
        attach.resolve('mpm', OPERATORS, (name,), GLUE)


# Inputs of active particles: a negative or non-finite mass, reference volume or modulus is refused at attach
# and on Solver.write; inactive slots are not checked. Slot 2 of the scene is inactive in every environment.
BAD_INPUTS = [('particle_mass', -1.), ('particle_mass', float('nan')), ('reference_volume', -.5),
              ('shear_modulus', float('inf')), ('bulk_modulus', -1.), ('viscosity', -2.),
              ('lame_lambda', float('nan'))]


def _fresh_sim(nenv=2):
    """A reference Sim with the numerics of ``scene_sim``, nothing attached."""
    from neuron_sim.sim import Sim
    from tests.mpm.wiring.test_mpm_volume_projection import XML

    sizes = dict(nparticle=3, grid_shape='3 2 2', nneighbor=8, nplane=0)
    numeric = ''.join(f'<numeric name="mpm_{name}" data="{value}"/>' for name, value in sizes.items())
    return Sim(XML.format(numeric), nenv=nenv, device='reference')


def _scene_state():
    from tests.mpm.wiring.test_mpm_volume_projection import scene_sim

    _, state = scene_sim()
    return {name: value.copy() for name, value in state.items()}


@pytest.mark.parametrize('name, value', BAD_INPUTS)
def test_attach_refuses_bad_inputs_of_active_particles(name, value):
    state = _scene_state()
    assert state['particle_valid'][1, 0]
    state[name][1, 0] = value
    with pytest.raises(ValueError, match=rf'mpm Options\.state: active particles .*{name}.* environments \[1\]'):
        _fresh_sim().attach(ns.mpm.Options(state=state))


def test_attach_does_not_check_inactive_slots():
    state = _scene_state()
    assert not state['particle_valid'][:, 2].any()
    state['particle_mass'][:, 2] = -1
    state['reference_volume'][:, 2] = float('nan')
    state['lame_lambda'][:, 2] = float('inf')
    _fresh_sim().attach(ns.mpm.Options(state=state))


def test_attach_keeps_a_negative_lame_lambda():
    state = _scene_state()
    state['lame_lambda'][:, :2] = -.25
    _fresh_sim().attach(ns.mpm.Options(state=state))


@pytest.mark.parametrize('name, value', BAD_INPUTS)
def test_write_refuses_bad_inputs_of_active_particles(name, value):
    from numpy.testing import assert_array_equal
    from tests.mpm.wiring.test_mpm_volume_projection import scene_sim

    sim, _ = scene_sim()
    solver = sim.solver('mpm')
    before = solver.read(name)[name]
    given = before.copy()
    given[0, 1] = value
    with pytest.raises(ValueError, match=rf'mpm solver: active particles .*{name}.* environments \[0\]'):
        solver.write(**{name: given})
    assert_array_equal(solver.read(name)[name], before)
    given = before.copy()
    given[:, 2] = value
    solver.write(**{name: given})
    assert_array_equal(solver.read(name)[name], given)


def test_write_checks_slots_it_makes_active():
    from numpy.testing import assert_array_equal
    from tests.mpm.wiring.test_mpm_volume_projection import scene_sim

    sim, _ = scene_sim()
    solver = sim.solver('mpm')
    volume = solver.read('reference_volume')['reference_volume'].copy()
    volume[1, 2] = float('nan')
    solver.write(reference_volume=volume)
    valid = solver.read('particle_valid')['particle_valid'].copy()
    valid[:, 2] = True
    with pytest.raises(ValueError, match=r'reference_volume.* environments \[1\]'):
        solver.write(particle_valid=valid)
    assert not solver.read('particle_valid')['particle_valid'][:, 2].any()
    volume[1, 2] = .5
    solver.write(particle_valid=valid, reference_volume=volume)
    assert_array_equal(solver.read('particle_valid')['particle_valid'], valid)


# A model whose wide step keeps its own bucket order (mpm_rebucket, several bricks), through a public Sim. On the
# simulator the solver keeps the slot order hidden: read() and write() speak particle order and a write that moves
# particles re-buckets them on the host before the frame is written. cpu ignores the partitions and has no buckets.

_REBUCKET_XML = ('<mujoco><option timestep=".002" gravity="0 0 -9.81"/><custom>{}</custom>'
                 '<worldbody><body><joint type="slide"/><geom size=".1" mass="1"/></body></worldbody></mujoco>')


def _rebucketed_sim(device, seed=3):
    """``(sim, bricks, state)``: the rebucketed cube scene of ``test_mpm_rebucket`` attached on ``device``."""
    from neuron_sim.sim import Sim
    from tests.mpm.core.test_mpm_rebucket import _cube_scene

    _, plan, bricks, data = _cube_scene(seed=seed)
    sizes = dict(nparticle=bricks.nparticle, grid_shape=' '.join(map(str, bricks.grid_shape)), nneighbor=8,
                 nplane=1, partitions=bricks.partitions, brick_rows=bricks.rows, rebucket=1,
                 brick_drift=bricks.drift)
    numeric = ''.join(f'<numeric name="mpm_{name}" data="{value}"/>' for name, value in sizes.items())
    sim = Sim(_REBUCKET_XML.format(numeric), nenv=1, device=device)
    state = {name: np.array(getattr(data, name), copy=True) for name in plan.shapes}
    sim.attach(ns.mpm.Options(state=state))
    return sim, bricks, state


def _strays(sim, bricks):
    """Whether any active particle of the stored frame (slot order) sits outside its bucket's reach."""
    from neuron_sim.mpm.core.mpm_spatial_step import host, static
    from neuron_sim.runtime import step_extension

    stored = step_extension.read_state(sim, 'mpm')
    active, node_index = host.stencil(stored['particle_position'][0], stored['particle_valid'][0],
                                      stored['grid_position'][0], bricks.grid_shape)
    return bool(static.strays(node_index, active, bricks).any())


def test_rebucketed_extension_carries_its_own_code():
    """The advance of a rebucketed model declares the binding that writes the moved fields and the code that
    matches it; the same layout declares an equal extension twice. Other models keep the plain binding."""
    from dataclasses import replace

    from neuron_sim.mpm.core import mpm_resident, mpm_step_state, step_mpm
    from neuron_sim.mpm.core.mpm_wide_step import static as wide
    from tests.mpm.core.test_mpm_rebucket import _kernel_scene, _numerics

    model, layout, bricks, _ = _kernel_scene()
    assert layout.binding == mpm_step_state.REBUCKETED
    extension = step_mpm.extension(layout)
    assert extension == step_mpm.extension(mpm_step_state.build(model, 1, np.float32))
    assert extension.implementation is not None and extension.implementation.binding == extension.binding
    assert extension.binding == replace(mpm_step_state.REBUCKETED, segment='mpm_step_entry')
    assert set(wide.MOVED) <= set(extension.binding.writes)
    plain = _numerics(bricks.nparticle, bricks.grid_shape, partitions=bricks.partitions, rows=bricks.rows)
    extension = step_mpm.extension(mpm_step_state.build(plain, 1, np.float32))
    assert extension.implementation is None and extension.binding == mpm_resident.BINDING


@pytest.mark.simulator
def test_rebucketed_write_and_step_on_the_simulator():
    from numpy.testing import assert_array_equal

    from tests.mpm.core.test_mpm_rebucket import H

    sim, bricks, _ = _rebucketed_sim('simulator')
    solver = sim.solver('mpm')
    assert solver._bricks == bricks
    frame = solver.read()
    identity = np.broadcast_to(np.arange(bricks.nparticle), frame['particle_id'].shape)
    assert_array_equal(frame['particle_id'], identity)
    assert not _strays(sim, bricks)

    # The frame read() gives, written back unchanged, changes nothing.
    solver.write(**frame)
    for name, value in solver.read().items():
        assert_array_equal(value, frame[name], err_msg=name)

    # particle_id is not written: only the identity read() gives is accepted.
    permuted = frame['particle_id'].copy()
    permuted[0, :2] = permuted[0, 1::-1]
    with pytest.raises(ValueError, match='particle_id'):
        solver.write(particle_id=permuted)

    # A refused write (every particle in one brick: more than a bucket holds) leaves the frame as it was.
    crowded = frame['particle_position'].copy()
    crowded[:] = frame['grid_position'][0, 0] + 1.2 * H
    with pytest.raises(ValueError, match='nothing is written'):
        solver.write(particle_position=crowded, particle_valid=np.ones_like(frame['particle_valid']))
    for name, value in solver.read().items():
        assert_array_equal(value, frame[name], err_msg=name)
    assert not _strays(sim, bricks)

    # Positions given in particle order read back in particle order once the host has re-bucketed them.
    position = frame['particle_position'].copy()
    position[0, :20, 0] += 6 * H
    solver.write(particle_position=position)
    after = solver.read()
    assert_array_equal(after['particle_position'], position)
    assert_array_equal(after['particle_id'], frame['particle_id'])
    for name in ('particle_velocity', 'particle_mass', 'reference_volume', 'affine'):
        assert_array_equal(after[name], frame[name], err_msg=name)
    assert not _strays(sim, bricks)

    sim.step()
    stepped = solver.read()
    assert_array_equal(stepped['particle_id'], frame['particle_id'])
    active = stepped['particle_valid'][0]
    assert np.isfinite(stepped['particle_position'][0, active]).all()
    assert not np.array_equal(stepped['particle_position'][0, active], position[0, active])


def test_rebucketed_model_on_cpu_writes_particle_id_as_given():
    """cpu ignores the partitions: no buckets, particle_id is a plain field, and the step runs the reference."""
    from numpy.testing import assert_array_equal

    sim, bricks, state = _rebucketed_sim('cpu')
    solver = sim.solver('mpm')
    assert solver._bricks is None
    assert_array_equal(solver.read('particle_id')['particle_id'], state['particle_id'])
    identity = state['particle_id'][:, ::-1].copy()
    solver.write(particle_id=identity)
    assert_array_equal(solver.read('particle_id')['particle_id'], identity)
    before = solver.read('particle_position', 'particle_valid')
    sim.step()
    after = solver.read('particle_position', 'particle_id')
    assert_array_equal(after['particle_id'], identity)
    active = before['particle_valid'][0]
    assert not np.array_equal(after['particle_position'][0, active], before['particle_position'][0, active])


@pytest.mark.chip
def test_rebucketed_output_slots_are_kept_under_the_declared_binding():
    """On trainium the pre-bound output slots of the advance sit under the binding the step declares and looks
    them up with (the rebucketed one here), not under the plain binding."""
    from neuron_sim.mpm.core import mpm_resident
    from neuron_sim.runtime import plan

    sim, _, _ = _rebucketed_sim('trainium')
    declared, = (item for item in plan.declarations(sim._model)
                 if isinstance(item, plan.StepExtension) and item.binding.segment == 'mpm_step_entry')
    assert declared.binding != mpm_resident.BINDING
    assert ('extension', declared.binding) in sim._data.spare
    assert ('extension', mpm_resident.BINDING) not in sim._data.spare
    sim.step()


@pytest.mark.parametrize('terms', ['mpm_heat_transfer', ns.ops.Use('mpm_heat_transfer', conductance=(1., 1., 1.))])
def test_attach_refuses_one_term_without_the_comma(terms):
    """One name or one ops.Use as terms is refused with the comma hint, not read one character at a time."""
    with pytest.raises(ns.errors.OptionsError, match='with the comma'):
        _fresh_sim().attach(ns.mpm.Options(state=_scene_state(), terms=terms))
