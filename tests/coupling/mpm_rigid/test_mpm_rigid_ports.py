"""Independent source ledger and exact quadratic PIC contact cases.
"""

import mujoco
import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.runtime import launcher, loader, step_extension
from neuron_sim.coupling.mpm_rigid import mpm_rigid_ports as ports
from neuron_sim.coupling.mpm_rigid.mpm_rigid_exchange import static as rigid
from neuron_sim.mpm.core import mpm_step_state as state
from neuron_sim.coupling.mpm_rigid.mpm_rigid_exchange import reference as numpy_ref
from neuron_sim.types import Data

PARTICLES = 'particle_position particle_velocity particle_mass particle_valid'
BODY = 'rigid_xpos rigid_xquat body_velocity omega'
SOURCES = (
    {'entry': f'particle_version grid_version response_version {PARTICLES} grid_origin grid_spacing'},
    {'entry': f'particle_version response_version contact_version dt boundary_id boundary_node boundary_body_id '
              f'enabled point normal distance friction rigid_id fixed body_mass inertia {BODY}',
     'grid': 'grid_version grid_position grid_mass grid_momentum'},
    {'entry': f'particle_version dt {PARTICLES}',
     'grid': 'grid_version node_index neighbor_valid weight', 'response': 'response_version grid_velocity'},
)
TARGETS = {
    'grid': 'node_index neighbor_valid weight weight_gradient grid_position grid_mass grid_momentum grid_version',
    'response': f'free_velocity wall_velocity grid_velocity impulse reaction body_impulse angular_impulse {BODY} '
                'response_version',
    'particles': 'particle_velocity_new particle_velocity particle_position particle_version',
}


def _model(neighbors=27, fibers=False):
    extra = '''<numeric name="mpm_ngroup" data="1"/>
               <numeric name="mpm_fiber_materials" data="1 0 0 0.5 1 2"/>''' if fibers else ''
    xml = f'''<mujoco><custom><numeric name="mpm_nparticle" data="2"/>
        <numeric name="mpm_grid_shape" data="4 3 5"/><numeric name="mpm_nneighbor" data="{neighbors}"/>
        <numeric name="mpm_nplane" data="2"/>{extra}</custom><worldbody><body/></worldbody></mujoco>'''
    return loader.put_model(mujoco.MjModel.from_xml_string(xml))


def _scene(count=1, dtype=np.float32, fibers=False):
    base = _model(fibers=fibers)
    model = step_extension.with_extensions(base, ports.build(base))
    data = launcher.bind_batch(model, Data(count, dtype))
    rows = np.arange(count)
    data.env_id[:] = rows + 101
    data.particle_id[:] = [9, 4]
    data.particle_version[:] = data.grid_version[:] = data.response_version[:] = rows
    data.contact_version[:] = rows + 1
    data.dt[:] = 1 / 16
    data.grid_spacing[:] = 1
    data.particle_position[:] = [1, 1, 2]
    data.particle_mass[:] = [1, 3]
    data.particle_velocity[:] = [[0, -5, 0], [0, -1, 0]]
    data.particle_valid[:] = True
    data.rigid_id[:] = [93, 14]
    data.rigid_xquat[..., 0] = 1
    data.rigid_xpos[:] = [0, 1, 2]
    data.body_mass[:] = 4
    data.inertia[:] = np.eye(3)
    data.fixed[:] = True
    data.boundary_id[:] = [8, 6]
    data.boundary_body_id[:] = [14, 93]
    data.boundary_node[:] = [22, 23]
    data.point[:] = [1, 1, 2]
    data.normal[:] = [0, 1, 0]
    data.distance[:] = 0.25
    data.enabled[:, 0] = True
    if fibers:
        data.group_id[:] = 17
        data.material_slot[:] = 0
        data.reference_direction[..., 0] = 1
        data.activation[:] = 0.5
    return model, data


@pytest.mark.parametrize('fibers', [False, True])
def test_formal_contract(fibers):
    model, data = _scene(7, fibers=fibers)
    extension = ports.build(model, 'coupled_step')
    plan = state.build(model, 7)
    assert extension.phase == 'advance' and extension.binding.segment == 'coupled_step'
    assert extension.state == plan.fields + rigid.FIELDS
    assert ports.STAGES == (rigid.REBUILD, rigid.BINDING, rigid.GATHER)
    inputs = set(plan.binding.reads) - {'grid_position', 'wall_velocity'}
    assert set(extension.binding.reads) == inputs.union(*(row['entry'].split() for row in SOURCES))
    assert set(extension.binding.writes) == set(state.CLEAR).union(*(row.split() for row in TARGETS.values()))
    for name in ('env_id', 'dt', 'grid_version', 'contact_version', 'response_version', 'particle_version'):
        assert getattr(data, name).shape == (7,)
    assert data.grid_mass.shape == (7, 60)
    assert data.weight.shape == (7, 2, 27)


def test_stage_sources_and_targets():
    model, data = _scene(7)
    for tag, spec in enumerate(ports.build(model).state, 1):
        if not spec.name.endswith('_version'):
            getattr(data, spec.name).fill(tag if spec.kind != 'bool' else False)
    sources = {'entry': vars(data)}
    calls = []

    def dispatch(model, batch, stage):
        index = len(calls)
        calls.append(stage)
        destination = tuple(TARGETS)[index]
        expected = {name: sources[owner][name] for owner, fields in SOURCES[index].items() for name in fields.split()}
        assert set(stage.reads) == expected.keys()
        assert stage.writes == tuple(TARGETS[destination].split())
        assert vars(batch).keys() == expected.keys() | set(stage.writes) | {'nenv', 'dtype'}
        for name, value in expected.items():
            assert_array_equal(getattr(batch, name), value)
            assert not getattr(batch, name).flags.writeable
        outputs = {}
        for tag, name in enumerate(stage.writes, 1):
            slot = getattr(batch, name)
            if name not in expected:
                assert_array_equal(slot, 0)
            outputs[name] = data.contact_version.copy() if name.endswith('_version') else np.full_like(slot, 100 + tag)
        sources[destination] = outputs
        return batch.replace(**outputs)

    result = ports.run(model, data, dispatch)
    assert calls == [rigid.REBUILD, rigid.BINDING, rigid.GATHER]
    for destination in TARGETS:
        for name, value in sources[destination].items():
            assert_array_equal(getattr(result, name), value)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('count', [1, 7, 129])
def test_shared_node_corrected_gather_and_reaction(count, dtype):
    model, data = _scene(count, dtype)
    data.grid_mass.fill(91)
    data.grid_momentum.fill(45)
    data.grid_velocity.fill(13)
    result = ports.run_reference(model, data)
    weight = (3 / 4) ** 3
    assert_array_equal(result.grid_mass.sum(axis=1), 4)
    assert_array_equal(result.grid_mass[:, 22], 4 * weight)
    assert_array_equal(result.grid_momentum[:, 22, 1], -8 * weight)
    assert_array_equal(result.free_velocity[:, 22, 1], -2)
    assert_array_equal(result.grid_velocity[:, 22], 0)
    assert_array_equal(result.particle_velocity[..., 1], -2 * (1 - weight))
    assert_array_equal(result.particle_velocity_new, result.particle_velocity)
    assert_array_equal(result.particle_position[..., 1], 1 - (1 - weight) / 8)
    assert_array_equal(result.impulse[:, 22, 1], 8 * weight)
    assert_array_equal(result.reaction[:, 0, 1], -8 * weight)
    assert_array_equal(result.body_impulse[:, 1], result.reaction[:, 0])
    assert_array_equal(result.angular_impulse[:, 1, 2], -8 * weight)
    assert_array_equal(result.body_impulse[:, 0], 0)
    assert_array_equal(data.grid_mass, 91)
    assert_array_equal(data.particle_position[..., 1], 1)


def test_outer_projection_commits_moving_body_once():
    model, data = _scene(fibers=True)
    data.fixed[:, 1] = False
    data.fiber_energy.fill(17)
    data.grid_position.fill(123)
    binding = ports.build(model).binding
    batch = launcher._ports(model, data, binding)
    updates = launcher._outputs(data, batch, ports.run_reference(model, batch), binding, forward=False)
    result = data.replace(**updates)
    assert_array_equal(result.grid_position[0, 22], [1, 1, 2])
    assert_array_equal(result.body_velocity[0, :, 1], [0, -27 / 32])
    assert_array_equal(result.omega[0, :, 2], [0, -27 / 8])
    assert_array_equal(result.rigid_xpos[0, :, 1], [1, 1 - 27 / 512])
    assert_array_equal(result.fiber_energy, 17)
    assert_array_equal(data.body_velocity, 0)


@pytest.mark.simulator
def test_exchange_simulator_ports():
    model, data = _scene()

    def dispatch(model, batch, stage):
        if stage == rigid.BINDING:
            return launcher.run_segment(model, batch, stage.segment, device='sim')
        return (numpy_ref.rebuild if stage == rigid.REBUILD else numpy_ref.gather)(model, batch)

    result = ports.run(model, data, dispatch)
    assert_array_equal(result.body_impulse[0, :, 1], [0, -27 / 8])
    assert_array_equal(result.particle_velocity[..., 1], -37 / 32)


@pytest.mark.parametrize('empty', [False, True])
def test_release_and_rebuild(empty):
    model, data = _scene()
    first = ports.run_reference(model, data)
    first.contact_version[:] = 2
    first.enabled[:] = False
    first.particle_valid[:] = not empty
    first.grid_mass.fill(777)
    first.grid_force.fill(91)
    second = ports.run_reference(model, first)
    for name in ('impulse', 'reaction', 'wall_velocity', 'body_impulse', 'angular_impulse', 'grid_force'):
        assert_array_equal(getattr(second, name), 0)
    assert_array_equal(second.grid_velocity, second.free_velocity)
    assert_array_equal(second.grid_mass.sum(), 0 if empty else 4)
    assert_array_equal(second.particle_version, 2)
    if empty:
        assert_array_equal(second.particle_position, first.particle_position)
        assert_array_equal(second.particle_velocity, first.particle_velocity)
        assert_array_equal(second.grid_momentum, 0)


@pytest.mark.parametrize('fibers', [False, True])
def test_material_and_row_permutation(fibers):
    model, data = _scene(7, fibers=fibers)
    plan = state.build(model, 7)
    history = set(plan.history) - {'particle_position', 'particle_velocity'}
    for tag, name in enumerate(sorted(history), 1):
        field = getattr(data, name)
        field[:] = (np.arange(7) + tag).reshape((7,) + (1,) * (field.ndim - 1)) / 32
    data.enabled[::2] = False
    first = ports.run_reference(model, data)
    order = [4, 1, 6, 0, 3, 2, 5]
    incoming = first.replace(**{spec.name: getattr(first, spec.name)[order] for spec in ports.build(model).state})
    incoming.contact_version[:] += 1
    result = ports.run_reference(model, incoming)
    for name in history | {'env_id', 'particle_id'}:
        assert_array_equal(getattr(result, name), getattr(data, name)[order])
    assert_array_equal(result.particle_version, np.array(order) + 2)
    assert_array_equal(result.body_impulse[:, 1, 1] < 0, np.array(order) % 2 == 1)


@pytest.mark.parametrize('name', ['grid_version', 'response_version', 'contact_version', 'particle_version'])
def test_uncommitted_entry(name):
    model, data = _scene(129)
    getattr(data, name)[-1] += 1
    with pytest.raises(ValueError, match='version'):
        ports.run(model, data, lambda *_: pytest.fail('invalid batch dispatched'))


@pytest.mark.parametrize('bad_stage', [rigid.REBUILD, rigid.BINDING, rigid.GATHER])
def test_stale_output_not_forwarded(bad_stage):
    model, data = _scene(7)
    calls = []

    def dispatch(model, batch, stage):
        calls.append(stage)
        stages = {rigid.REBUILD: numpy_ref.rebuild, rigid.BINDING: numpy_ref.run, rigid.GATHER: numpy_ref.gather}
        result = stages[stage](model, batch)
        if stage == bad_stage:
            getattr(result, stage.writes[-1])[-1] -= 1
        return result

    with pytest.raises(ValueError, match=bad_stage.segment):
        ports.run(model, data, dispatch)
    assert calls[-1] == bad_stage
    assert_array_equal(data.grid_mass, 0)


@pytest.mark.parametrize('name', ['dt', 'env_id', 'particle_version'])
def test_reject_scalar_column(name):
    model, data = _scene()
    with pytest.raises(ValueError, match=name):
        ports.run_reference(model, data.replace(**{name: getattr(data, name)[:, None]}))


def test_unknown_reaction_target():
    model, data = _scene()
    data.boundary_body_id[0, 0] = 1
    with pytest.raises(ValueError, match='boundary_body_id'):
        ports.run_reference(model, data)


def test_fused_step_is_not_a_rebuild():
    with pytest.raises(ValueError, match='27'):
        ports.build(_model(neighbors=8))
