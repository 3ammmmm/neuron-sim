"""Contact report against an independent solved-frame MuJoCo C reference: the reference, the public query and the kernel.
"""

import mujoco
import numpy as np
import pytest

from neuron_sim.contact.core.contact_compact.reference import compact
from neuron_sim.io.reset.indexed_reset_step.reference import indexed_reset_step
from neuron_sim.runtime import loader
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import slot_of_contact
from neuron_sim.sensors.contact.contact_report.host import contact_report
from neuron_sim.sensors.contact.contact_report.reference import run
from neuron_sim.sensors.contact.contact_report.static import BINDING, ContactReport
from tests.constraint.core.test_efc_jac import compile_program
from tests.contact.core.test_contact_force import _scene


def frames(monkeypatch, cone, dtype, nenv, *, gap=False, manifold=False, adhesive=False):
    from tests.support.mujoco_reference.kernel_compare import metrics, mjref

    if manifold:
        mjm = mujoco.MjModel.from_xml_string(f'''<mujoco><option cone="{cone}"/><worldbody>
            <geom type="plane" size="1 1 .1"/><body pos="0 0 .09"><joint type="free" frictionloss=".01"/>
            <geom type="box" size=".2 .15 .1"/></body></worldbody></mujoco>''')
    else:
        mjm = _scene(cone)
        mjm.geom_quat[0] = [np.cos(.21), np.sin(.21), 0, 0]
    if gap:
        mjm.pair_gap[:] = .04
    if adhesive:
        mjm.pair_adhesion[:] = np.arange(1, mjm.npair + 1)
    model = loader.put_model(mjm)
    sources = []
    for env in range(nenv):
        source = mujoco.MjData(mjm)
        source.qvel[:] = np.sin(np.arange(mjm.nv) + env) * .18
        source.qpos[2::7] -= np.arange(mjm.nbody - 1) * .001 + env * .00001
        if manifold:
            source.qpos[0] = env * .01
        elif gap:
            source.qpos[2] = .125
        elif env % 4 == 1:
            source.qpos[9] += 1
        elif env % 4 == 2:
            source.qpos[2::7] += 1
        elif env % 4 == 3:
            source.qpos[2:23:7] += 1
        source.qpos[:] = source.qpos.astype(dtype)
        source.qvel[:] = source.qvel.astype(dtype)
        mujoco.mj_forward(mjm, source)
        sources.append(source)
    data = loader.put_data(mjm, sources, model, dtype)
    if adhesive:
        assert np.any(data.contact_adhesion > 0)
    contacts = [mjref.contacts(mjm, source) for source in sources]
    replay = [metrics.replay32_source(mjm, source.geom_xpos, source.geom_xmat, contact)
              for source, contact in zip(sources, contacts, strict=True)]
    matches = metrics.match_contacts(mjm, contacts, loader.get_data(model, data), 'contact_assemble',
                                     metrics.Tolerances.load().for_model('primitives'),
                                     'float64' if dtype == np.float64 else 'float32', dtype,
                                     pointwise=dtype == np.float64, replay=replay)
    for result in matches.results:
        assert result.ok, result.line()
    references = []
    for env, source in enumerate(sources):
        source.efc_force[:] = source.efc_force.astype(dtype)
        source.contact.friction[:] = source.contact.friction.astype(dtype)
        records = {}
        for ordinal, slot in enumerate(slot_of_contact(mjm, source, model)):
            contact = source.contact[ordinal]
            if slot in matches.loose_slots[env]:
                assert ordinal in matches.loose_mj[env]
                np.testing.assert_array_equal(data.contact_pos[env, slot], contact.pos.astype(dtype))
            elif contacts[env]['active'][ordinal]:
                assert matches.slot_to_mj[env][slot] == ordinal
            else:
                assert contact.efc_address < 0
            local = np.empty(6)
            mujoco.mj_contactForce(mjm, source, ordinal, local)
            basis = contact.frame.reshape(3, 3).astype(dtype).astype(float)
            terms = basis * local[:3, None]
            records[slot] = (contact.geom.copy(), contact.pos.astype(dtype), basis[0], terms.sum(0),
                             abs(terms).sum(0), dtype(contact.dist))
        assert len(records) == source.ncon
        references.append(records)
    return model, data, references


def check(report, refs, ids, limit, dtype):
    eps = 16 * np.finfo(dtype).eps
    peak = 0.
    assert report.force.shape == (len(refs), limit, 3)
    assert report.net_force.shape == (len(refs), len(ids), 3)
    for value in vars(report).values():
        assert value.dtype == (dtype if value.dtype.kind == 'f' else np.int32)
    for env, records in enumerate(refs):
        count = min(len(records), limit)
        assert report.total_count[env] == len(records)
        assert report.count[env] == count
        assert report.overflow[env] == len(records) - count
        assert report.assembly_overflow[env] == 0
        slots = report.slot[env, :count]
        assert len(set(slots)) == count and set(slots) <= records.keys()
        assert sorted(records[slot][-1] for slot in slots) == sorted(record[-1] for record in records.values())[:count]
        net = np.zeros((len(ids), 3))
        scale = np.zeros_like(net)
        for rank, slot in enumerate(slots):
            pair, point, normal, force, terms, _ = records[slot]
            np.testing.assert_array_equal(report.geom[env, rank], pair)
            np.testing.assert_array_equal(report.pos[env, rank], point)
            np.testing.assert_array_equal(report.normal[env, rank], normal)
            ratio = abs(report.force[env, rank] - force) / (eps * (terms + 1))
            assert np.all(ratio <= 1), (env, slot, ratio)
            peak = max(peak, ratio.max())
            for geom, sign in zip(pair, (-1, 1), strict=True):
                if geom in ids:
                    column = ids.index(geom)
                    net[column] += sign * force
                    scale[column] += abs(force)
        ratio = abs(report.net_force[env] - net) / (eps * (scale + 1))
        assert np.all(ratio <= 1), (env, ratio)
        peak = max(peak, ratio.max(initial=0))
        for field in (report.slot, report.geom):
            np.testing.assert_array_equal(field[env, count:], -1)
        for field in (report.pos, report.normal, report.force):
            np.testing.assert_array_equal(field[env, count:], 0)
    return peak


@pytest.mark.parametrize('cone', ['pyramidal', 'elliptic'])
@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('limit', [0, 3, 5])
def test_solved(monkeypatch, cone, dtype, limit):
    model, data, refs = frames(monkeypatch, cone, dtype, 7)
    ids = (5, 0, 2, 1)
    actual = run(model, data, geom_ids=ids, capacity=limit)
    check(actual, refs, ids, limit, dtype)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_adhesive_contacts(monkeypatch, dtype):
    model, data, refs = frames(monkeypatch, 'elliptic', dtype, 7, adhesive=True)
    check(run(model, data), refs, tuple(range(6)), 5, dtype)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_gap(monkeypatch, dtype):
    model, data, refs = frames(monkeypatch, 'elliptic', dtype, 1, gap=True)
    assert len(refs[0]) == 5 and data.ncon[0] == 4
    check(run(model, data), refs, tuple(range(6)), 5, dtype)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_tied_points(monkeypatch, dtype):
    model, data, refs = frames(monkeypatch, 'pyramidal', dtype, 1, manifold=True)
    assert len(refs[0]) == 4 and make_constraint_layout(model).contact_efc_address[0] > 0
    assert len({tuple(record[3]) for record in refs[0].values()}) == 4
    check(run(model, data, capacity=2), refs, (0, 1), 2, dtype)


@pytest.mark.parametrize('fault', ['address', 'side', 'environment'])
def test_detect_corruption(monkeypatch, fault):
    model, data, refs = frames(monkeypatch, 'elliptic', np.float32, 7)
    if fault == 'address':
        starts = make_constraint_layout(model).contact_efc_address[-2:]
        data.efc_force[0, starts] = data.efc_force[0, starts[::-1]]
    actual = run(model, data)
    if fault == 'side':
        actual.net_force[:, 0] *= -1
    elif fault == 'environment':
        actual.force[[0, 4]] = actual.force[[4, 0]]
    with pytest.raises(AssertionError):
        check(actual, refs, tuple(range(6)), 5, np.float32)


@pytest.mark.parametrize('device', ['reference', pytest.param('sim', marks=pytest.mark.simulator)])
def test_reset_and_permute(device, monkeypatch):
    model, data, refs = frames(monkeypatch, 'pyramidal', np.float32, 7)
    order = [3, 2, 5, 6, 4, 0, 1]
    data = indexed_reset_step(model, data, [4]).data
    refs[4] = {}
    moved = data.replace(**{name: getattr(data, name)[order] for name in BINDING.reads})
    before = {name: getattr(moved, name).copy() for name in BINDING.reads}
    ids = (0, 5, 1)
    report = contact_report(model, moved, device=device, geom_ids=ids, capacity=3)
    check(report, [refs[env] for env in order], ids, 3, np.float32)
    report.pos.fill(123)
    for name, value in before.items():
        np.testing.assert_array_equal(getattr(moved, name), value)


@pytest.mark.parametrize('device', ['reference', pytest.param('sim', marks=pytest.mark.simulator)])
def test_reordered_same_dim_slots(device, monkeypatch):
    model, data, refs = frames(monkeypatch, 'elliptic', np.float32, 7)
    left, right = make_constraint_layout(model).contact_efc_address[-2:]
    for name in BINDING.reads:
        field = getattr(data, name)
        if name.startswith('contact_'):
            field[:, [-2, -1]] = field[:, [-1, -2]]
        elif name.startswith('efc_'):
            field[:, left:right + 6] = np.concatenate((field[:, right:right + 6], field[:, left:right]), axis=1)
    refs = [{7 - slot if slot >= 3 else slot: value for slot, value in records.items()} for records in refs]
    check(contact_report(model, data, device=device), refs, tuple(range(6)), 5, np.float32)


@pytest.mark.parametrize('device', ['reference', pytest.param('sim', marks=pytest.mark.simulator)])
def test_upstream_overflow(device):
    mjm = mujoco.MjModel.from_xml_string('''<mujoco><custom><numeric name="max_contact_points" data="2"/></custom>
        <worldbody><geom type="plane" size="1 1 .1"/><body pos="0 0 .08"><freejoint/>
        <geom type="box" size=".2 .2 .1"/></body></worldbody></mujoco>''')
    model = loader.put_model(mjm)
    source = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, source)
    assert source.ncon == 4
    data = loader.put_data(mjm, [source], model, np.float32)
    assembled = compact(model, data)
    report = contact_report(model, assembled, device=device, capacity=1)
    assert (report.total_count[0], report.count[0], report.overflow[0], report.assembly_overflow[0]) == (2, 1, 1, 2)
    np.testing.assert_array_equal(report.net_force[0, 0], -report.force[0, 0])
    np.testing.assert_array_equal(report.net_force[0, 1], report.force[0, 0])


@pytest.mark.parametrize('device', ['reference', pytest.param('sim', marks=pytest.mark.simulator)])
def test_empty_layout(device):
    model = loader.put_model(mujoco.MjModel.from_xml_string('<mujoco/>'))
    data = loader.make_data(model, 7, np.float32)
    check(contact_report(model, data, device=device), [{}] * 7, (), 0, np.float32)


@pytest.mark.simulator
def test_zero_limit_and_no_sums(monkeypatch):
    from tests.support import kernel_contract_checks as _testing

    model, data, refs = frames(monkeypatch, 'elliptic', np.float32, 129)
    with _testing.simulator_only():
        report = contact_report(model, data, device='sim', geom_ids=[], capacity=0)
    check(report, refs, (), 0, np.float32)


@pytest.mark.simulator
def test_nonempty_batch_boundary(monkeypatch):
    from tests.support import kernel_contract_checks as _testing

    model, data, refs = frames(monkeypatch, 'pyramidal', np.float32, 129)
    ids = (5, 0, 2)
    assert refs[128]
    with _testing.simulator_only():
        report = contact_report(model, data, device='sim', geom_ids=ids, capacity=3)
    check(report, refs, ids, 3, np.float32)


@pytest.mark.simulator
@pytest.mark.parametrize(('limit', 'ids'), [(3, (0, 2)), (0, (0, 2)), (3, ()), (0, ())])
def test_resident_reads_only_results(monkeypatch, limit, ids):
    from neuron_sim.runtime import device as _device
    from tests.support import kernel_contract_checks as _testing

    model, data, refs = frames(monkeypatch, 'pyramidal', np.float32, 7)
    resident = _device.DeviceData(data.nenv, data.dtype, {}, {}, {})
    values = {}
    reads = []

    def launch(model, private, kernel, launches):
        assert private is not resident
        with _testing.simulator_only():
            values.update(zip(kernel.writes, kernel.simulate_batch(*next(kernel.batches(data))), strict=True))

    def read(private, name):
        reads.append(name)
        return values[name][:data.nenv].reshape(data.nenv, *private.fields[name][0])

    monkeypatch.setattr(_device, '_launch', launch)
    monkeypatch.setattr(_device, 'read_field', read)
    report = contact_report(model, resident, geom_ids=ids, capacity=limit)
    assert tuple(reads) == tuple(name for name in BINDING.writes if getattr(report, name).size)
    assert not resident.tensors and not resident.fields
    check(report, refs, ids, limit, np.float32)


@pytest.mark.parametrize('kwargs', [dict(capacity=-1), dict(geom_ids=[0, 0]), dict(geom_ids=[6]), dict(device='bad')])
def test_invalid_query(monkeypatch, kwargs):
    model, data, _ = frames(monkeypatch, 'elliptic', np.float32, 1)
    with pytest.raises(ValueError):
        contact_report(model, data, **kwargs)


@pytest.mark.parametrize('backend', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize(('cone', 'nenv', 'limit', 'gap', 'adhesive'), [
    ('pyramidal', 129, 5, False, False), ('elliptic', 7, 3, False, False),
    ('pyramidal', 1, 5, True, False), ('elliptic', 1, 5, False, False), ('pyramidal', 7, 2, False, False),
    ('elliptic', 7, 0, False, False), ('pyramidal', 7, 4, False, True),
])
def test_report(monkeypatch, tmp_path, backend, cone, nenv, limit, gap, adhesive):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sensors.contact.contact_report import kernel as contact_report
    from tests.support import kernel_contract_checks as _testing

    manifold = limit == 2
    model, data, refs = frames(monkeypatch, cone, np.float32, nenv, gap=gap, manifold=manifold, adhesive=adhesive)
    ids = (1, 0) if manifold else (5, 2, 0, 1)
    numpy_ref = run(model, data, geom_ids=ids, capacity=limit)
    kernel = contact_report.build(model, (nenv + 127) // 128, geom_ids=ids, capacity=limit)
    assert kernel.sbuf_peak <= _conv.CAPACITY
    args, = kernel.batches(data)
    if backend == 'nki':
        with _testing.simulator_only():
            values = kernel.simulate_batch(*args)
    else:
        with kernel.compilation(tmp_path):
            values, seconds, stats = compile_program(kernel, args, tmp_path)
        assert 0 < kernel.sbuf_allocated <= _conv.CAPACITY
    fields = {name: np.empty_like(value) for name, value in vars(numpy_ref).items() if not value.size}
    for name, value in zip(kernel.writes, values, strict=True):
        reference = getattr(numpy_ref, name)
        assert value.shape[:2] == (128, kernel.G) and value.dtype == reference.dtype
        fields[name] = value.reshape(128 * kernel.G, *reference.shape[1:])[:nenv]
        if name not in ('force', 'net_force'):
            np.testing.assert_array_equal(fields[name], reference)
        else:
            scale = abs(reference)
            if name == 'net_force':
                scale = abs(numpy_ref.force).sum(axis=1, keepdims=True)
            assert np.all(abs(fields[name] - reference) <= 16 * np.finfo(np.float32).eps * (1 + scale))
    check(ContactReport(**fields), refs, ids, limit, np.float32)


@pytest.mark.simulator
def test_nki_wrong_side(monkeypatch):
    from neuron_sim.sensors.contact.contact_report import kernel as contact_report
    from tests.support import kernel_contract_checks as _testing

    model, data, refs = frames(monkeypatch, 'elliptic', np.float32, 1)
    original = contact_report._totals

    def flip(cx, ids, geom, force, dest):
        original(cx, ids, geom, force, dest)
        first = dest.rows(0, 1)
        cx.issue('scale', first, first, -1.)

    monkeypatch.setattr(contact_report, '_totals', flip)
    from neuron_sim.sensors.contact.contact_report.host import contact_report as query

    with _testing.simulator_only():
        actual = query(model, data, device='sim')
    with pytest.raises(AssertionError):
        check(actual, refs, tuple(range(6)), 5, np.float32)
