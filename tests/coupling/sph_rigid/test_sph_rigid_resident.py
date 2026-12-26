"""Run the mapped exchange leaf, not an emulation of a resident device session.
"""

from dataclasses import replace
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.runtime import loader
from neuron_sim.coupling.sph_rigid.sph_rigid_exchange.static import BINDING, STATE
from neuron_sim.coupling.sph_rigid.sph_rigid_exchange.reference import run as numpy_ref
from tests.coupling.sph_rigid.test_sph_rigid_exchange import reference, scene

pytest_plugins = ('tests.coupling.sph_rigid.test_sph_rigid_exchange',)


@pytest.fixture(scope='module')
def model():
    return loader.put_model(mujoco.MjModel.from_xml_string('<mujoco/>'))


def _dispatch(model, backend, frame, entry):
    from neuron_sim.coupling.sph_rigid import sph_rigid_resident as resident
    from neuron_sim.coupling.sph_rigid.sph_rigid_exchange import kernel as exchange
    from neuron_sim.runtime import conv as _conv, resident_plan as _resident_plan

    guard, launch = backend
    parent = frame.stage
    child = parent.target
    stage, = child.steps
    assert set(child.inputs) == set(BINDING.reads)
    assert set(child.outputs) == set(BINDING.writes)
    assert not child.inputs.keys() & child.values.keys()
    assert len(set(parent.outputs.values())) == len(child.outputs)
    assert set(frame.next_state) == set(STATE)
    prefix = f'f{frame.ports.frame}_'
    for name in STATE:
        assert frame.next_state[name] == (prefix + 'sph_exit_' + name if name in ('pos', 'vel')
                                          else parent.outputs[name])
    aliases = dict(fluid_density='sph_density', pair='sph_boundary_pair', pair_valid='sph_boundary_pair_valid',
                   smoothing_length='sph_support', reference_density='sph_material_params_0',
                   pressure_coefficient='sph_material_params_1', viscosity='model_viscosity',
                   body_mass='rigid_mass', inertia='rigid_body_inertia', boundary_local='boundary_boundary_local',
                   wall_body_id='boundary_wall_body_id')
    rigid = ('xpos', 'xquat', 'velocity', 'omega', 'fixed', 'kinematic')
    sources = {prefix + aliases.get(name, ('rigid_' if name in rigid else 'sph_') + name): getattr(entry, name)
               for name in BINDING.reads}
    assert set(resident.FRAME_OUTPUTS).isdisjoint(child.inputs)
    leaf = _resident_plan._leaf(stage, model, parent.name, stage.inputs, stage.outputs, child.inputs | child.values)
    assert 0 < leaf.kernel.sbuf_peak <= _conv.CAPACITY
    physical = SimpleNamespace(nenv=entry.nenv, sizes=entry.sizes,
                               **{port: sources[parent.inputs[local]] for port, local in leaf.inputs.items()})
    with guard():
        result = exchange.execute(leaf.kernel, physical, launch)
    values = {leaf.outputs[port]: result[name]
              for port, name in zip(leaf.kernel.output_names, leaf.kernel.writes, strict=True)}
    exported = {parent.outputs[name]: values[local] for name, local in child.outputs.items()}
    return {name: exported[prefix + 'exchange_' + name] for name in BINDING.writes}


def _compare(actual, expected, entry, label):
    maximum = absolute = 0.
    for name in BINDING.writes:
        value, target = actual[name], expected[name]
        assert value.shape == target.shape
        if name == 'bad_mass':
            assert_array_equal(value, target, strict=True)
            continue
        assert value.dtype == np.float32
        error = abs(value.astype(float) - target)
        ratio = error / (16 * float(np.finfo(np.float32).eps) * (1 + abs(target)))
        maximum = max(maximum, ratio.max())
        absolute = max(absolute, error.max())
        if label != 'trajectory':
            assert np.all(ratio <= 1), (name, ratio.max())
            if name not in STATE:
                assert_array_equal(value[target == 0], 0)
            elif name not in ('pos', 'vel'):
                mask = entry['fixed'] | entry['kinematic']
                assert_array_equal(value[mask].view(np.uint32), entry[name][mask].view(np.uint32))


@pytest.mark.simulator
@pytest.mark.parametrize(('case', 'count'), [
    ('stationary', 1), ('moving', 4), ('shared', 128), ('tail', 129), ('empty', 4),
    ('withdraw', 4), ('reroute', 4), ('contact', 4),
])
def test_exchange_frame(model, backend, case, count):
    from neuron_sim.coupling.sph_rigid import sph_rigid_resident as resident
    from neuron_sim.coupling.sph_rigid.sph_rigid_exchange import kernel as exchange

    data = scene(np.float32, count)
    identities = dict(boundary_id=np.tile([21, 13, 9, 5], (count, 1)), body_id=np.tile([40, 20], (count, 1)))
    if case == 'stationary':
        data['fixed'][:] = True
        data['velocity'][:] = data['omega'][:] = 0
    elif case == 'shared':
        data['wall_body_id'][:] = 1
    elif case == 'empty':
        data['pair'] = data['pair'][:, :0]
        data['pair_valid'] = data['pair_valid'][:, :0]
    elif case == 'contact':
        data['kinematic'][:] = True
        data['pair_valid'][:, 1:] = False
        data['pair_valid'][:, 0] = True
    trajectory = data.copy()
    frames = 4 if case == 'contact' else 2 if case in ('moving', 'withdraw', 'reroute', 'tail') else 1
    for index in range(frames):
        if case == 'contact':
            data['xpos'][:, 1, 0] = (3., 1., 3., 1.)[index]
            trajectory['xpos'][:, 1, 0] = data['xpos'][:, 1, 0]
        if index and case == 'withdraw':
            data['pair_valid'][:] = False
        if index and case == 'reroute':
            data['wall_body_id'][:, 2] = 0
            data['wall_id'][:, 1] = 1
        entry = exchange.bind(**data)
        frame = resident.bind_frame(index, entry, **identities)
        expected = reference(data)
        actual = _dispatch(model, backend, frame, entry)
        _compare(actual, expected, data, 'closed')
        _compare(actual, numpy_ref(**data)._asdict(), data, 'float32')
        continuous = reference(trajectory)
        _compare(actual, continuous, data, 'trajectory')
        loaded = case != 'empty' and not (case == 'withdraw' and index) and (case != 'contact' or index % 2)
        for name in ('force', 'reaction', 'body_force'):
            assert_array_equal(np.any(actual[name] != 0, axis=(1, 2)), bool(loaded))
        if case == 'shared':
            assert np.all(np.any(actual['force'][:, :2], axis=2))
            assert_array_equal(actual['body_force'][:, 0], 0)
        data.update({name: actual[name] for name in STATE})
        trajectory.update({name: continuous[name] for name in STATE})


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('fault', ['stale', 'duplicate'])
def test_reject_bad_wiring(level, fault):
    from neuron_sim.coupling.sph_rigid import sph_rigid_resident as resident
    from neuron_sim.coupling.sph_rigid.sph_rigid_exchange import kernel as exchange

    entry = exchange.bind(**scene(np.float32, 4))
    identities = dict(boundary_id=np.tile(np.arange(4), (4, 1)), body_id=np.tile([1, 2], (4, 1)))
    ports = resident.bind_frame(1, entry, **identities).ports
    if fault == 'stale':
        proposed = replace(ports, current=tuple(replace(link, frame=0) if link.target == 'sph.boundary_pos' else link
                                                for link in ports.current))
        reason = 'invalid current'
    else:
        proposed = replace(ports, reaction=(*ports.reaction, ports.reaction[-1]))
        reason = 'duplicate commit'
    with pytest.raises(ValueError, match=reason):
        resident.bind_frame(1, entry, **identities, proposed=proposed)
