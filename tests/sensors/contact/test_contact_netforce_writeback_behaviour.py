"""CONTACT net force must follow retained mixed-group rows across frames."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import make_contact_layout
from tests.support.contact.contact_row_identity import contact_row_identity
from neuron_sim.sensors.contact.contact_netforce_writeback import reference as contact_netforce_writeback
from tests.contact.slots.test_capped_contact_import import FIELDS
from tests.contact.slots.test_contact_row_identity import _check_rows
from tests.contact.slots.test_mixed_group_forward_records import _check_slots, _frame

CONTACT = int(mujoco.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS)
FULL = (1.5, 1.03, 1.18, 1.08, 1.10)
SWAPPED = (1.5, 1.10, 1.03, 1.08, 1.18)
TIED = (1.5, 1.03, 1.10, 1.08, 1.10)


def _model(dtype):
    from tests.support.mujoco_reference import mjref

    axes = ('0 0 1', '1 0 0', '0 1 0', '0 0 1', '-1 0 0')
    bodies = ''.join(f'<body><joint type="slide" axis="{axis}"/><geom name="ball{index}" size=".25"/></body>'
                     for index, axis in enumerate(axes))
    pairs = '<pair geom1="other" geom2="ball0" condim="1"/>'
    pairs += ''.join(f'<pair geom1="base" geom2="ball{index}" condim="{dim}" friction=".73 .51 .1 .1 .1"/>'
                     for index, dim in enumerate((3, 3, 1, 3), start=1))
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco><default><geom contype="0" conaffinity="0"/></default>
      <custom><numeric name="max_contact_points" data="2"/></custom>
      <worldbody><geom name="base" size="1"/><geom name="other" size="1"/>{bodies}</worldbody>
      <contact>{pairs}</contact>
      <sensor><clock/><contact name="forward" geom1="base" reduce="netforce" data="force" num="2"/>
        <contact geom1="base" reduce="mindist" data="force"/>
        <contact name="reverse" geom2="base" reduce="netforce" data="force"/><clock/></sensor></mujoco>''')
    mjm.dof_frictionloss[[0, 2]] = .5
    return mjref.round_model_f32(mjm) if dtype == np.float32 else mjm


def _retained(source, pairs, dtype):
    capped = np.flatnonzero(source.contact.dim == 3)
    ranked = capped[np.argsort(source.contact.dist[capped], kind='stable')]
    keep = source.contact.dim == 1
    keep[ranked[:2]] = True
    actual = np.array([tuple(pair) in pairs for pair in source.contact.geom], dtype=bool)
    if dtype == np.float32 and ranked.size > 2:
        cutoff = source.contact.dist[ranked[1]]
        tied = capped[np.abs(source.contact.dist[capped] - cutoff) <= 16 * np.finfo(dtype).eps * abs(cutoff)]
        assert actual[tied].sum() == keep[tied].sum()
        keep[tied] = actual[tied]
    np.testing.assert_array_equal(actual, keep)
    return keep


def _contacts(mjm, sources, retained, data):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    expected = []
    replay = [] if data.dtype == np.float32 else None
    for source, keep in zip(sources, retained, strict=True):
        records = {key: value[keep] for key, value in mjref.contacts(mjm, source).items()}
        expected.append(records)
        if replay is not None:
            replay.append(metrics.replay32_source(mjm, source.geom_xpos, source.geom_xmat, records))
    actual = {'contact_' + key: getattr(data, 'contact_' + key) for key in FIELDS}
    match = metrics.match_contacts(mjm, expected, actual, 'contact_assemble', metrics.Tolerances.load(),
                                   np.dtype(data.dtype).name, data.dtype, params=True, replay=replay)
    assert all(check.ok for check in match.results), [check.line() for check in match.results if not check.ok]


def _reference(mjm, source, keep, dtype):
    for field in (source.contact.frame, source.contact.friction, source.efc_force):
        field[:] = field.astype(dtype)
    world = np.zeros((source.ncon, 3))
    local = np.empty(6)
    base = mjm.geom('base').id
    for record, contact in enumerate(source.contact):
        mujoco.mj_contactForce(mjm, source, record, local)
        assert local[0] > 0
        if base not in contact.geom:
            continue
        sign = 1 if contact.geom[0] == base else -1
        world[record] = sign * (local[:3] @ contact.frame.reshape(3, 3))
    expected = world[keep].sum(axis=0)
    if not keep.all():
        assert (~keep).sum() == 1 and np.any(world[~keep])
        with pytest.raises(AssertionError):
            _compare(world.sum(axis=0).astype(dtype), expected, dtype)
    return expected


def _compare(actual, expected, dtype):
    testing.assert_fields({'sensordata': actual}, {'sensordata': expected}, 'sensor_acc', dtype=dtype)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('frames', [
    [((1.5, 1.03, 1.5, 1.08, 1.10),)],
    [(FULL,)],
    [(FULL, TIED), (SWAPPED, TIED)],
    [(FULL,), ((1.08, 1.5, 1.5, 1.5, 1.5),)],
    [(FULL,), ((1.5,) * 5,)],
    [(TIED,)],
], ids=['uncut', 'dropped', 'exchange', 'no-match', 'empty', 'tie'])
def test_retained_netforce(monkeypatch, dtype, frames):
    mjm = _model(dtype)
    model = loader.put_model(mjm).cast(dtype)
    layout = make_contact_layout(model)
    candidate = {key: start for key, ((_, start, width),) in layout.candidates.items() if width == 1}
    assert len(candidate) == 5 and np.count_nonzero(layout.contact_dim == 3) == 2
    starts = make_constraint_layout(model).contact_efc_address
    data = loader.make_data(model, len(frames[0]), dtype)
    data.sensordata[:] = 101 + np.arange(data.sensordata.size).reshape(data.sensordata.shape)
    previous = None
    for poses in frames:
        sources, packed, candidates = _frame(mjm, model, poses, dtype, candidate)
        types = np.stack([source.efc_type for source in sources])
        ids = np.stack([source.efc_id for source in sources])
        before = data
        data, address, identities = contact_row_identity(before, layout, 1, 3, candidates, packed, types, ids)
        data = data.replace(efc_force=np.zeros_like(data.efc_force), efc_active=np.zeros_like(data.efc_active))
        retained, expected = [], []
        for env, source in enumerate(sources):
            _check_slots(source, env, layout, 1, candidate, before, data, address)
            pairs = _check_rows(source, data, env, identities[env])
            keep = _retained(source, pairs, dtype)
            retained.append(keep)
            assert source.ncon == sum(height < 1.25 for height in poses[env])
            source.efc_force[:] = (1 + env + np.arange(source.nefc)) ** 2 / 7
            expected.append(_reference(mjm, source, keep, dtype))
            rows = np.flatnonzero((types[env] >= CONTACT) & (identities[env] >= 0))
            offsets = rows - source.contact.efc_address[ids[env, rows]]
            dest = starts[identities[env, rows]] + offsets
            data.efc_force[env, dest] = source.efc_force[rows]
            data.efc_active[env, dest] = True
        _contacts(mjm, sources, retained, data)
        expected = np.stack(expected)
        if previous is not None:
            assert not np.array_equal(previous, expected[0])
        previous = expected[0]
        sentinel = data.sensordata.copy()
        data = contact_netforce_writeback.run(model, data)
        assert data.sensordata.dtype == dtype
        untouched = np.ones(mjm.nsensordata, dtype=bool)
        for name, sign in [('forward', 1), ('reverse', -1)]:
            sensor = mjm.sensor(name).id
            start = mjm.sensor_adr[sensor]
            interval = slice(start, start + mjm.sensor_dim[sensor])
            untouched[interval] = False
            target = np.zeros((data.nenv, mjm.sensor_dim[sensor]))
            target[:, :3] = sign * expected
            _compare(data.sensordata[:, interval], target, dtype)
        np.testing.assert_array_equal(data.sensordata[:, untouched], sentinel[:, untouched])
