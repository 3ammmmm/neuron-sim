"""Per-frame C replay from the public Sim's actual incoming state."""

from copy import copy

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime.step_extension import enable, read_state
from neuron_sim.io.randomization.step_randomization import extensions
from neuron_sim.sim import Sim
from neuron_sim.contact.core.contact_assemble.static import BINDING as CONTACT
from neuron_sim.io.randomization.randomize_step.static import MATERIAL
from neuron_sim.io.randomization.randomize_step.reference import randomize_step
from tests.support.cases.cone_step_reference import TABLE, metrics, mjref
from tests.support.cases.randomization_override_reference import FORWARD, STATE, _install, randomization_override_step
from tests.io.randomization.test_randomization_override_reference import STEP, _physics
from tests.io.randomization.test_randomize_step_adapter_behaviour import _bits, _config, _inputs
from tests.io.randomization.test_step_randomization_behaviour import _check, _expected
from tests.io.randomization.test_step_randomization_behaviour import level as level
from tests.rigid.core.test_body_override_com_pos import _reference


def _xml(contact, integrator):
    kind = 'slide' if contact else 'hinge'
    constraint = 'enable' if contact else 'disable'
    return f'''<mujoco><option timestep=".00390625" solver="Newton" iterations="2" integrator="{integrator}">
    <flag island="disable" constraint="{constraint}"/></option><default><geom condim="1"/></default>
    <worldbody><geom type="plane" size="2 2 .1"/>
    <body simple="false"><joint type="{kind}" axis="0 0 1"/>
    <inertial mass="2" pos="0 0 0" diaginertia="5 4 3"/>
    <geom size=".125"/><geom size=".1" pos="0 0 2" contype="0" conaffinity="0"/>
    </body></worldbody></mujoco>'''


def _contacts(model, entry, record, sim):
    output = sim.read(*CONTACT.writes)
    for row in range(len(entry['qpos'])):
        local = copy(model)
        _install(local, record, row)
        source = mujoco.MjData(local)
        mujoco.mj_setConst(local, source)
        for name in (*STATE, 'qfrc_applied'):
            setattr(source, name, entry[name][row])
        mujoco.mj_fwdPosition(local, source)
        dtype = entry['qpos'].dtype
        if dtype == np.float32:
            source.geom_xpos[:] = source.geom_xpos.astype(dtype)
            source.geom_xmat[:] = source.geom_xmat.astype(dtype)
            mujoco.mj_collision(local, source)
        records = mjref.contacts(local, source)
        replay = metrics.replay32_source(local, source.geom_xpos, source.geom_xmat, records)
        fields = {key: value[row:row + 1] for key, value in output.items()}
        match = metrics.match_contacts(local, [records], fields, 'contact_assemble', TABLE, dtype.name, dtype,
                                        params=True, pointwise=dtype == np.float64, replay=[replay])
        for report in match.results:
            assert report.ok, report.line()
        assert len(match.slot_to_mj[0]) == source.ncon - match.dropped == fields['ncon'][0]
        if match.dropped:
            assert source.ncon == 2 and fields['ncon'][0] == 1
            kept = match.slot_to_mj[0][0]
            assert source.contact.dist[kept] == source.contact.dist.min()
            if dtype == np.float64:
                assert kept == source.contact.dist.argmin()


def _com(model, entry, record, sim):
    sources = [_reference(model, qpos, record, row) for row, qpos in enumerate(entry['qpos'])]
    for field, actual in sim.read('subtree_com', 'cinert', 'cdof').items():
        expected = np.stack([getattr(source, field) for source in sources])
        floor, tol = TABLE.for_model('*').lookup('com_pos', field, actual.dtype.name)
        report = metrics.check_array(field, actual, expected.reshape(actual.shape), floor, tol, actual.dtype)
        assert report.ok, report.line()


def _mass(sim, record, contact):
    values = sim.read('M', 'qLDiagInv')
    mass = record['body_mass'][:, 1].astype(float)
    if not contact:
        radius = record['body_ipos'][:, 1, :2].astype(float)
        mass = record['body_inertia'][:, 1, 2, 2] + mass * (radius**2).sum(axis=1)
    for segment, field, target in (('crb', 'M', mass), ('factor_m', 'qLDiagInv', 1 / mass)):
        actual = values[field]
        floor, tol = TABLE.for_model('*').lookup(segment, field, actual.dtype.name)
        report = metrics.check_array(field, actual, target.reshape(actual.shape), floor, tol, actual.dtype)
        assert report.ok, report.line()


@pytest.mark.parametrize('device,dtype', [('reference', np.float64), ('reference', np.float32), ('sim', np.float32)])
@pytest.mark.parametrize('contact,integrator', [(False, 'RK4'), (True, 'Euler')])
def test_frame(level, device, dtype, contact, integrator):
    case = _inputs(dtype)
    case['ranges']['material_offset'][..., 1] = .125
    if contact:
        case['ranges']['mass_scale'][1] = 1
    cfg = _config(case)
    record = randomize_step(**case)
    selected = np.array([True, True, False, True, False, True, False])
    apply = selected & (np.arange(7) != 1)
    xml = _xml(contact, integrator)
    model = mujoco.MjModel.from_xml_string(xml)
    if dtype == np.float32:
        model = mjref.round_model_f32(model)
    sim = Sim(xml, 7, device, dtype)
    original = {name: getattr(sim._model, name).copy() for name in ('body_mass', 'body_ipos', 'geom_friction')}
    enable(sim, *extensions(cfg, material=contact), **cfg.pack(record),
           randomize_selected=selected, randomize_apply=apply)
    positions = np.full((7, 1), .1171875, dtype)
    positions[2::3] = .25
    sim.write(qpos=positions, qvel=np.full_like(positions, -.25), qfrc_applied=np.full_like(positions, 3.5))
    for _ in range(2):
        level.clear()
        entry = {**record, **sim.read(*STATE, 'qfrc_applied')}
        sim.forward()
        assert 'randomize_step' not in level
        for name, value in cfg.pack(record).items():
            _bits(read_state(sim)[name], value)
        _mass(sim, record, contact)
        _com(model, entry, record, sim)
        if contact:
            _contacts(model, entry, record, sim)
        expected = _expected(case, record, selected, apply)
        entry.update(sim.read(*STATE, 'qfrc_applied'))
        reference = randomization_override_step(model, record['env_ids'], selected, entry, expected)
        level.clear()
        sim.step()
        if device == 'sim':
            assert level.count('randomize_step') == 1
            assert level.count('randomize_com_entry') == (4 if integrator == 'RK4' else 1)
            assert level.count('randomize_material_entry') == int(contact)
        record = _check(sim, cfg, expected, record, selected)
        _mass(sim, expected, contact)
        if contact:
            _com(model, entry, expected, sim)
            _contacts(model, entry, expected, sim)
            assert np.any(reference['qfrc_constraint'])
        _physics(sim.read(*STEP, 'qacc_warmstart', *FORWARD), reference)
        for name, value in original.items():
            _bits(getattr(sim._model, name), value)


def test_disabled(level):
    level.clear()
    sim = Sim(_xml(False, 'Euler'), 1, 'sim')
    sim.write(qfrc_applied=np.array([[5]], np.float32))
    sim.step()
    assert not level and not read_state(sim)
    assert sim.read('M')['M'].item() == 3


@pytest.mark.parametrize('device,dtype', [('reference', np.float64), ('sim', np.float32)])
def test_capped_mapping(level, device, dtype):
    xml = '''<mujoco><custom><numeric name="max_contact_points" data="1"/></custom>
    <option iterations="1"><flag island="disable"/></option><default><geom condim="1"/></default>
    <worldbody><geom type="plane" size="2 2 .1"/><body simple="false"><joint type="slide"/>
    <geom size=".125" pos="-.25 0 0" priority="1" mass="1"/>
    <geom size=".125" pos=".25 0 0" priority="1" mass="1"/></body></worldbody></mujoco>'''
    case = _inputs(dtype, 1)
    case['ranges']['material_offset'][..., 1] = .125
    cfg = _config(case)
    record = randomize_step(**case)
    mapping = [1, 2, 0]
    sim = Sim(xml, 1, device, dtype)
    enable(sim, *extensions(cfg, material=True, geom_source=mapping), **cfg.pack(record),
           randomize_selected=case['selected'], randomize_apply=case['apply'])
    sim.write(qpos=np.array([[.1171875]], dtype))
    sim.forward()
    model = mujoco.MjModel.from_xml_string(xml)
    if dtype == np.float32:
        model = mjref.round_model_f32(model)
    mapped = {**record, **{name: record[name][:, mapping] for name in MATERIAL}}
    _contacts(model, sim.read(*STATE, 'qfrc_applied'), mapped, sim)
    assert sim.read('ncon')['ncon'].item() == 1
