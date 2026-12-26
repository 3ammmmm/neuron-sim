"""The controls of the cable-rigid link are checked when it is attached and on every write, the same on every device.

The link's own settings (link_rest_length, link_stiffness, link_damping) are finite floats per (env, link), with
stiffness and damping >= 0; the other names are cable frame controls, checked as ``ns.cable.Options`` checks them.
On device "reference" a live segment's payout length must also lie within its bounds, and a max_length of +inf is
taken (written as the largest float32).
"""

from types import SimpleNamespace

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim.cable.core import cable_step_state as grid
from neuron_sim.cable.core.cable_batch_state import reference as batch
from neuron_sim.coupling.cable_rigid.cable_rigid_step import host as cable_rigid_step
from neuron_sim.errors import OptionsError
from neuron_sim.runtime import loader
from tests.support.cases import cable_rigid_sequence as sequence

NENV = 2
LABEL = r'coupling Options\.links: cable-rigid link: '


def _grid(length=1.):
    """A (2, 1, 5) grid with one live cable of four segments and payout ``length``."""
    return {'arc': np.zeros((NENV, 1, 5), np.float32), 'length': np.full((NENV, 1, 4), length, np.float32),
            'node_id': np.broadcast_to(np.arange(5), (NENV, 1, 5)).copy()}


def _cable(device='reference', links=2):
    sim = SimpleNamespace(_data=SimpleNamespace(nenv=NENV), _device=device)
    return cable_rigid_step.Cable(sim, tuple(range(links)))


@pytest.mark.parametrize('device', ['reference', 'sim', 'trn'])
def test_good_controls_pass_on_every_device(device):
    _cable(device).check_controls(_grid(), dict(link_stiffness=np.full((NENV, 2), 4.), link_damping=.5,
                                                link_rest_length=1., inv_mass=1., speed=-.25, min_length=.5,
                                                max_length=np.inf), initial=True)


@pytest.mark.parametrize('device', ['reference', 'sim', 'trn'])
@pytest.mark.parametrize('controls, message', [
    (dict(gravity=1.), r"unknown controls \['gravity'\]; controls are inv_mass, .*link_damping"),
    (dict(previous={}), r"unknown controls \['previous'\]"),
    (dict(link_stiffness=-1.), r"controls\['link_stiffness'\] must be finite and nonnegative in float32"),
    (dict(link_damping=np.inf), r"controls\['link_damping'\] must be finite and nonnegative"),
    (dict(link_rest_length=np.nan), r"controls\['link_rest_length'\] must be finite in float32"),
    (dict(link_stiffness=np.ones(3)), r"controls\['link_stiffness'\] must be float values that broadcast to \(2, 2\)"),
    (dict(speed=np.array([[[0., np.nan, 0., 0.]], [[0., 0., 0., 0.]]])), r"controls\['speed'\] must be finite"),
    (dict(inv_mass=-1.), r"controls\['inv_mass'\] must be finite and nonnegative"),
    (dict(min_length=2., max_length=1.), 'controls min_length must not exceed max_length'),
])
def test_bad_controls_are_refused_with_the_same_error_on_every_device(device, controls, message):
    with pytest.raises(OptionsError, match=LABEL + message):
        _cable(device).check_controls(_grid(), controls, initial=True)


def test_a_bound_given_alone_is_compared_with_the_bound_other_one():
    cable = _cable('sim')
    cable._bound_controls = lambda: {'max_length': np.float32(1.)}
    with pytest.raises(OptionsError, match='min_length must not exceed max_length'):
        cable.check_controls(_grid(.5), dict(min_length=2.))
    cable.check_controls(_grid(.5), dict(min_length=.25))


@pytest.mark.parametrize('controls, length', [
    (dict(min_length=2.), 1.),
    (dict(max_length=.5), 1.),
    ({}, -1.),
])
def test_reference_refuses_a_payout_length_outside_its_bounds(controls, length):
    with pytest.raises(OptionsError, match=LABEL + r'on device "reference" .*environment 0 cable slot 0 segment 0'):
        _cable('reference').check_controls(_grid(length), controls, initial=True)
    _cable('sim').check_controls(_grid(length), controls, initial=True)


def test_reference_skips_empty_slots():
    target = _grid(1.)
    target['node_id'][..., 3:] = -1               # two live segments; the others hold no payout
    target['length'][..., 2:] = 50.
    _cable('reference').check_controls(target, dict(max_length=2.), initial=True)


XML = """<mujoco><option timestep=".125" gravity="0 0 0"/>
<custom><numeric name="cable_ncable" data="1"/><numeric name="cable_capacity" data="5"/></custom>
<worldbody>
<body pos="-1.95 .04 -.07"><joint axis="0 0 1"/><inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/></body>
<body pos="2 -.06 .04"><joint axis="0 0 1"/><inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/></body>
</worldbody></mujoco>"""
MATERIALS = {5: batch.Binding(.0625, .03125, 1.)}


def _attached(**controls):
    """The public cable-rigid link on cpu (the scene of test_cable_rigid_plain_install)."""
    data = sequence.inputs(NENV, False, 5)
    sample = next(sequence.frames(data))
    state = batch.empty(NENV, 1, 5, np.float32)
    state.cable_id[:] = 5
    state.node_id[:] = np.arange(5)
    state.arc[:] = sample['arc'][..., ::2]
    state.position[:] = sample['position'][:, :, ::2]
    state.velocity[:] = sample['velocity'][:, :, ::2]
    state.fixed[..., [0, -1]] = True
    state.reference_length[:] = [.75, .875, 1., .9375]
    state.mass[:] = [.5, .75, 1., .625]
    target = grid.pack(loader.put_model(loader.compile_source(XML)), state, length=np.full_like(state.mass, 1.625),
                       moving=np.ones((*state.cable_id.shape, 2), bool))
    mounts = tuple(cable_rigid_step.EndpointBinding(int(identity), 5, link + 1, tuple(data['anchor'][0, link]),
                                                    coordinate=float(data['coordinate'][0, link]))
                   for link, identity in enumerate(data['connection_id'][0]))
    # a control given by the caller replaces the scene's own value of it
    controls = {'link_stiffness': data['stiffness'] / 4, 'link_damping': data['damping'], **controls}
    sim = ns.Sim(XML, NENV, 'cpu')
    sim.attach(ns.coupling.Options(ns.coupling.Link(
        'cable', 'rigid', target=target, bindings=MATERIALS, endpoints=mounts, **controls)))
    sim.write(qpos=data['phase'], qvel=data['spin'])
    return sim


def test_an_unbounded_max_length_steps_on_cpu():
    sim = _attached(max_length=np.inf)
    sim.step()
    assert np.isfinite(sim.read('qpos', 'qvel')['qvel']).all()
    sim.solver('coupling').write(max_length=np.inf)
    sim.step()
    assert np.isfinite(sim.read('qpos', 'qvel')['qvel']).all()


@pytest.mark.parametrize('controls, message', [
    (dict(link_stiffness=-1.), r"controls\['link_stiffness'\] must be finite and nonnegative"),
    (dict(min_length=-1.), r"controls\['min_length'\] must be finite and nonnegative"),
])
def test_attach_refuses_bad_controls(controls, message):
    with pytest.raises(OptionsError, match=LABEL + message):
        _attached(**controls)


@pytest.mark.parametrize('controls, message', [
    (dict(gravity=1.), r"unknown controls \['gravity'\]"),
    (dict(speed=np.nan), r"controls\['speed'\] must be finite"),
    (dict(link_damping=-1.), r"controls\['link_damping'\] must be finite and nonnegative"),
    (dict(min_length=4.), 'on device "reference" every live segment needs min_length <= length <= max_length'),
])
def test_write_refuses_bad_controls_and_binds_nothing(controls, message):
    sim = _attached()
    sim.step()
    before = {name: np.array(value, copy=True) for name, value in sim.solver('coupling').read().items()}
    with pytest.raises(OptionsError, match=LABEL + message):
        sim.solver('coupling').write(**controls)
    after = sim.solver('coupling').read()
    for name, value in before.items():
        np.testing.assert_array_equal(after[name], value, err_msg=name)
