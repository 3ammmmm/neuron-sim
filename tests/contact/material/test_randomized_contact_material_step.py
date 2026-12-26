"""Follow a public draw through both material launches into Newton."""

from dataclasses import replace
from inspect import signature
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.runtime import launcher, step_extension
from neuron_sim.contact.material import step_contact_material
from neuron_sim.io.randomization import step_randomization
from tests.support import fixtures as testing
from neuron_sim.sim import Sim
from neuron_sim.contact.material.material_response_step import static as response
from neuron_sim.io.randomization.randomize_material_entry.static import OUTPUTS
from neuron_sim.io.randomization.randomize_step.reference import randomize_step
from tests.io.randomization.test_randomize_step_adapter_behaviour import _bits, _config, _inputs
from tests.io.randomization.test_step_randomization_behaviour import LEAVES, _check, _expected
from tests.io.randomization.test_randomized_contact_material_reference import FIELDS, check_randomized_contact, first_contact, randomized_contact_case, randomized_contact_trace
from tests.io.randomization.test_randomize_step import _compiled

DRAW, COM, INSTALL = LEAVES
MIX, ROWS = response.BINDING.segment, response.RESPONSE.segment
ORDER = ('randomize_step_adapter', COM, 'contact_assemble', 'com_vel', INSTALL, MIX,
         'constraint_assemble', ROWS, 'solve_newton')
SCENE = '''<mujoco><option fricmix="geometric" timestep=".00390625" iterations="2" ls_iterations="4">
    <flag island="disable"/></option><worldbody>
    <geom type="plane" size="2 2 .1" friction=".3 .02 .005" solref=".02 .7" solimp=".4 .8 .01 .3 2"/>
    <body simple="false"><joint type="slide" axis="0 0 1"/>
    <inertial mass="2" pos="0 0 0" diaginertia="5 4 3"/>
    <geom size=".125" friction=".7 .04 .002" solref=".04 1" solimp=".6 .7 .02 .5 3"/>
    </body></worldbody></mujoco>'''
equal = np.testing.assert_array_equal


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=[pytest.mark.simulator, pytest.mark.compiled])])
def engine(request, tmp_path_factory):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    original = _conv.Kernel.simulate_batch
    programs, calls = {}, []

    def launch(leaf, *args):
        if leaf.segment not in (*LEAVES, MIX, ROWS):
            return original(leaf, *args)
        calls.append(leaf.segment)
        assert 0 < leaf.sbuf_peak <= _conv.CAPACITY
        if request.param == 'nki':
            with _testing.simulator_only():
                return original(leaf, *args)
        if leaf.function not in programs:
            if leaf.segment == COM:
                leaf = replace(leaf, input_names=tuple(f'arg{index}' for index in range(len(args))))
            if leaf.segment in (MIX, ROWS):
                leaf = replace(leaf, input_names=tuple(signature(leaf.function.func).parameters),
                               output_names=leaf.writes)
            programs[leaf.function] = _compiled(leaf, tmp_path_factory.mktemp(leaf.segment))
        return programs[leaf.function](*args)

    with patch.object(_conv.Kernel, 'simulate_batch', launch):
        yield calls


def _step(sim, calls, size):
    from tests.support import kernel_contract_checks as _testing

    dispatch = launcher._dispatch
    inputs, outputs, order = {}, {}, []

    def observe(model, data, segment, device):
        assert device == 'sim'
        if segment in ORDER:
            order.append(segment)
            inputs[segment] = data
        result, record = dispatch(model, data, segment, device)
        if segment in ORDER:
            outputs[segment] = result
        return result, record

    calls.clear()
    with patch.object(launcher, '_dispatch', observe), _testing.simulator_only():
        sim.step()
    assert tuple(order) == ORDER
    assert calls == [name for name in (*LEAVES, MIX, ROWS) for _ in range((size + 127) // 128)]
    return inputs, outputs


def _source(case, size):
    source = _inputs(size=size)
    source.update(case['source'], channel=51, selected=np.ones(size, bool), apply=np.ones(size, bool))
    source['material'] = dict(group=np.arange(2), **{name: getattr(case['model'], name) for name in FIELDS})
    source['ranges']['material_offset'][..., 1] = case['span']
    source['ranges']['mass_scale'][1] = 1
    source['ranges']['shape_scale'][:] = 1
    source['ranges']['com_offset'][:] = 0
    for name in ('body_ipos', 'reference'):
        source['inertia'][name][:] = 0
    return source


@pytest.fixture(scope='module', params=[(size, rule) for size in (1, 7, 129) for rule in ('product', 'mean')],
                ids=lambda item: f'{item[0]}-{item[1]}')
def trajectory(engine, request):
    size, rule = request.param
    case = randomized_contact_case(size, np.float32)
    trace = list(randomized_contact_trace(case, rule))
    check_randomized_contact(case, trace, rule)
    bounce = trace[0]['bounce'].copy()
    case['enabled'][:] = True
    source = _source(case, size)
    config = _config(source)
    record = randomize_step(**source)
    selected = np.arange(size) % 3 != 1
    mapping = (0, 1) if rule == 'product' else (1, -1)
    sim = Sim(SCENE, size, 'sim')
    step_extension.enable(sim, *step_randomization.extensions(config, material=True, geom_source=mapping),
                          *step_contact_material.extensions(rule), **config.pack(record),
                          randomize_selected=selected, randomize_apply=selected, geom_material=bounce.copy())
    frames = []
    for index in range(2):
        speed = case['speed'] * np.float32(1 + index / 2)
        sim.write(qpos=case['data'].qpos[:, 2:3], qvel=speed[:, None])
        expected = _expected(source, record, selected, selected)
        inputs, outputs = _step(sim, engine, size)
        record = _check(sim, config, expected, record, selected)
        for name in FIELDS:
            _bits(getattr(inputs[INSTALL], 'randomize_' + name), record[name])
        sides = np.concatenate([expected[name] for name in FIELDS], axis=2)
        if mapping[1] == -1:
            sides[:, 0] = sides[:, 1]
            sides[:, 1] = case['base'][1]
        state = step_extension.read_state(sim)
        _bits(state['geom_material'], bounce)
        _bits(inputs[MIX].geom_material, bounce)
        reference = first_contact(case, sides, bounce, False, rule)
        frames.append((inputs, outputs, state, sides, speed, reference))
    return case, rule, bounce, frames


def _mixed(data, reference):
    from tests.support import kernel_contract_checks as _testing

    active = reference['active']
    actual = {name: getattr(data, name)[active] for name in OUTPUTS}
    expected = {name: reference[name][active] for name in OUTPUTS}
    testing.assert_fields(actual, expected, 'contact_assemble', dtype=np.float32)
    _testing.assert_kernel_fields('contact_assemble', '*', actual, expected)


def _soft_rows(entry, soft):
    """Vertical slider: all four edges see the same speed, saturated impedance and mass 2."""
    active = soft.efc_active
    friction = entry.contact_friction[..., 0].astype(float)
    timeconst, damping = np.moveaxis(entry.contact_solref.astype(float), -1, 0)
    impedance = entry.contact_solimp[..., 1].astype(float)
    assert np.all(-entry.contact_dist[entry.contact_cand >= 0] > entry.contact_solimp[..., 2][entry.contact_cand >= 0])
    mean_inverse_mass = (1 / 2) / 3
    invweight = 2 * mean_inverse_mass * (1 + friction**2) * friction**2
    diagonal = impedance / (invweight * (1 - impedance))
    aref = -2 * entry.qvel / (impedance * timeconst) - entry.contact_dist / (impedance * (timeconst * damping)**2)
    expected = dict(efc_D=diagonal, efc_aref=aref)
    testing.assert_fields({name: getattr(soft, name)[active] for name in expected},
                          {name: np.broadcast_to(value, active.shape)[active] for name, value in expected.items()},
                          'constraint_assemble', dtype=np.float32)


def test_committed_contact(trajectory):
    case, _, _, frames = trajectory
    for inputs, outputs, _, _, _, reference in frames:
        equal(outputs['contact_assemble'].ncon, case['active'].astype(np.int32))
        equal(inputs[INSTALL].contact_cand, reference['contact_cand'])
        for data in (outputs['contact_assemble'], inputs[MIX], inputs['constraint_assemble']):
            equal(data.contact_cand, reference['contact_cand'])
            equal(np.where(data.contact_cand[..., None] >= 0, data.contact_geom, -1), reference['contact_geom'])
            equal(data.contact_geom, outputs['contact_assemble'].contact_geom)
        _mixed(inputs['constraint_assemble'], reference)
        for name in OUTPUTS:
            value = getattr(outputs[INSTALL], name)
            _bits(value, getattr(inputs[MIX], name))
            _bits(value, getattr(inputs['constraint_assemble'], name))
        soft = outputs['constraint_assemble']
        _soft_rows(inputs['constraint_assemble'], soft)
        for field in ('solref', 'solimp'):
            rows = getattr(soft, 'efc_' + field)
            mixed = getattr(inputs['constraint_assemble'], 'contact_' + field)
            _bits(rows[soft.efc_active], np.broadcast_to(mixed, rows.shape)[soft.efc_active])


def _close(name, value, expected):
    assert value.shape == expected.shape and value.dtype == np.float32
    ratio = np.max(abs(value.astype(float) - expected) / (16 * np.finfo(np.float32).eps * (1 + abs(expected))))
    assert ratio <= 1, (name, ratio)
    equal(value[expected == 0], 0)


def test_current_response(trajectory):
    case, _, _, frames = trajectory
    for inputs, outputs, state, _, speed, reference in frames:
        velocity = np.where(case['active'], speed, 0)[:, None].astype(float)
        target = np.where(velocity < -reference['threshold'], -velocity * reference['restitution'], 0.)
        reference = dict(reference, normal_velocity=velocity, restitution_target=target)
        for name in response.BINDING.writes:
            _close(name, state[name], reference[name])
            _bits(getattr(outputs[MIX], name), state[name])
        soft = inputs[ROWS]
        _bits(soft.efc_aref, outputs['constraint_assemble'].efc_aref)
        _bits(soft.normal_velocity, state['normal_velocity'])
        _bits(soft.restitution_target, state['restitution_target'])
        equal(soft.efc_active, np.broadcast_to(reference['active'], soft.efc_active.shape))
        floor = (target - velocity) / .00390625
        expected = np.where(target > 0, np.maximum(soft.efc_aref, floor), soft.efc_aref)
        rows = outputs[ROWS].efc_aref
        assert np.any(expected > soft.efc_aref)
        _close('normal floor', rows, expected)
        held = expected == soft.efc_aref
        _bits(rows[held], soft.efc_aref[held])
        _bits(inputs['solve_newton'].efc_aref, rows)


def test_reject_wrong_source(trajectory):
    case, rule, bounce, frames = trajectory
    inputs, _, state, sides, _, reference = frames[-1]
    actual = inputs['constraint_assemble']
    _mixed(actual, reference)
    stale = sides.copy()
    stale[0, 0] = frames[0][3][0, 0]
    wrong_side = sides.copy()
    wrong_side[:, 0] = sides[:, 1]
    faults = [stale, wrong_side]
    if len(sides) > 1:
        faults.append(np.broadcast_to(sides[:1], sides.shape))
        swapped = bounce.copy()
        swapped[[0, -1], 1] = bounce[[-1, 0], 1]
        faulty = first_contact(case, sides, swapped, False, rule)
        with pytest.raises(AssertionError, match='restitution'):
            _close('restitution', state['restitution'], faulty['restitution'])
    for wrong in faults:
        faulty = first_contact(case, wrong, bounce, False, rule)
        with pytest.raises(AssertionError, match='contact_friction'):
            _mixed(actual, faulty)
