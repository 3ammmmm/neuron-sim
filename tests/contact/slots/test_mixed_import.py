import numpy as np
import pytest

from tests.support import fixtures as testing
from neuron_sim.contact.slots.uncapped_contact_import import uncapped_contact_import
from tests.contact.slots import test_uncapped_contact_import as fixture
from tests.contact.slots.test_refresh_fixed_slots_kernel import _run


def _points(fields):
    dist = fields['dist']
    return np.concatenate((fields['pos'], dist[..., None], fields['frame'].reshape(*dist.shape, 9)), axis=-1)


def _inputs(kernel, candidates, records, target):
    from neuron_sim.contact.slots import mixed_width_contact_import as device

    arrays = [_points(candidates), candidates['active']]
    end = 2 + len(device.PACKED)
    for name, shape, dtype in zip(device.PACKED, kernel.shapes[2:end], kernel.dtypes[2:end], strict=True):
        field = np.full((len(records), *shape[2:]), 0 if name == 'active' else -37, dtype=dtype)
        for env, record in enumerate(records):
            values = _points(record) if name == 'points' else record[name]
            field[env].flat[:values.size] = values.ravel()
        arrays.append(field)
    arrays.extend(target[name] for name in device.SLOTS)
    lanes = np.arange(128 * kernel.G) % len(records)
    return [array[lanes].astype(dtype).reshape(shape) for array, shape, dtype in
            zip(arrays, kernel.shapes, kernel.dtypes, strict=True)]


@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                      pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('nenv,cycle,neighbor', [
    (1, ('two', 'one', 'empty', 'two'), False), (7, ('one', 'two'), False),
    (129, ('two', 'one', 'empty'), False), (3, ('two', 'one'), True), (1, ('empty',), False),
], ids=['retire-refill', 'permuted', 'partition-tail', 'neighbor', 'zero-capacity'])
def test_import(nenv, cycle, neighbor, compiled, tmp_path, monkeypatch):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.contact.slots import mixed_width_contact_import as device

    if neighbor:
        xml = fixture.MODEL.replace('<worldbody>', '<worldbody><geom name="far" type="cylinder" pos="20 0 0" '
                                                  'size=".1 .2"/>')
        xml = xml.replace('</contact>', '<pair geom1="ball" geom2="far" condim="1"/></contact>')
        monkeypatch.setattr(fixture, 'MODEL', xml)
    mjm, model, layout, data = fixture._scene(monkeypatch, np.float32, nenv)
    from tests.support.mujoco_reference.kernel_compare import metrics

    tolerances = metrics.Tolerances.load()
    kernel = device.build(model, (nenv + 127) // 128, nrecord=0 if cycle == ('empty',) else 4)
    assert kernel.sbuf_peak <= _conv.CAPACITY
    group = layout.contact_dim == 3
    addr = np.full((nenv, layout.ncon_max), -1, np.int32)
    if neighbor:
        assert list(group) == [False, True, True, True]
        for name in device.SLOTS:
            field = addr if name == 'contact_efc_address' else getattr(data, name)
            field[:, 0] = np.arange(nenv).reshape((nenv,) + (1,) * (field.ndim - 2)) + 10
        data.contact_cand[:, 0] = layout.ncand - 1
        data.contact_dim[:, 0] = 1
        data.contact_geom[:, 0] = [mjm.geom(name).id for name in ('ball', 'far')]
    for step in range(len(cycle)):
        states = [cycle[(step + env) % len(cycle)] for env in range(nenv)]
        candidates, records, sources = fixture._frame(mjm, model, states, np.float32)
        for env in range(1, nenv, 2):
            records[env] = {key: values[::-1] for key, values in records[env].items()}
        base = {name: getattr(data, name) for name in device.SLOTS if name != 'contact_efc_address'}
        base['contact_efc_address'] = addr
        reference, expected_addr = uncapped_contact_import(data, layout, 3, candidates, records)
        expected = {name: getattr(reference, name).copy() for name in base if name != 'contact_efc_address'}
        expected['contact_efc_address'] = expected_addr
        for name, field in expected.items():
            field[:, ~group] = base[name][:, ~group]
        neighbors = np.count_nonzero(base['contact_cand'][:, ~group] >= 0, axis=1)
        expected['ncon'] = reference.ncon + neighbors.astype(np.int32)
        folder = tmp_path / str(step)
        folder.mkdir()
        outputs = _run(kernel.function, _inputs(kernel, candidates, records, base), compiled, folder)
        got = {}
        for name, out in zip(kernel.writes, outputs, strict=True):
            want = expected[name]
            lanes = np.arange(128 * kernel.G) % nenv
            values = out.reshape(len(lanes), *want.shape[1:])
            assert values.dtype == (np.int32 if want.dtype.kind == 'i' else np.float32), name
            np.testing.assert_array_equal(values, want[lanes], err_msg=name)
            got[name] = values[:nenv]
        testing.assert_fields(got, expected, 'contact_assemble', dtype=np.float32)
        addr = got.pop('contact_efc_address')
        updated = data.replace(**got)
        ball_slot = np.flatnonzero(group)[-1]
        original, imported = [], []
        for env, source in enumerate(sources):
            for contact in source.contact:
                if contact.geom[0] == mjm.geom('ball').id:
                    original.append(contact.pos.copy())
                    imported.append(updated.contact_pos[env, ball_slot])
        if original:
            limits = tolerances.lookup('contact_assemble', 'contact_pos', 'kernel')
            result = metrics.check_array('ball position', np.asarray(imported), np.asarray(original),
                                         *limits, np.float32)
            assert result.ok, result.line()
        if not neighbor:
            for env, (state, source) in enumerate(zip(states, sources, strict=True)):
                fixture._check_env(mjm, data, updated, addr, env, source, state)
                if state == 'one':
                    ball_row, = np.flatnonzero(records[env]['geom'][:, 0] == mjm.geom('ball').id)
                    assert ball_row < 2
                    np.testing.assert_array_equal(records[env]['geom'][ball_row], updated.contact_geom[env, 2])
                    assert updated.contact_cand[env, 1] == addr[env, 1] == -1
        data = updated
