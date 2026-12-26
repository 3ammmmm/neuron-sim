"""Compare local records at both execution levels, using C's valid run interval.
"""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.rigid.tendons.tendon.static import STAGES
from neuron_sim.rigid.tendons.spool_path_records.reference import spool_path_records
from tests.constraint.core.test_efc_jac import compile_program
from tests.rigid.tendons.test_tendon import _SPOOL_IDLER_XML, _SPOOL_XML, _spool_idler_qpos


def _stage(mjm, poses):
    for name in ('qpos0', 'geom_size', 'wrap_prm'):
        field = getattr(mjm, name)
        field[:] = field.astype(np.float32)
    states = []
    for pose in poses:
        state = mujoco.MjData(mjm)
        state.qpos[:] = pose.astype(np.float32)
        states.append(state)
    states = testing.staged(mjm, states, *STAGES)
    for state in states:
        for name in ('geom_xpos', 'geom_xmat', 'site_xpos', 'xaxis'):
            field = getattr(state, name)
            field[:] = field.astype(np.float32)
    return states, testing.staged(mjm, states, 'mj_tendon')


def _as_fields(count, obj, xyz, mjm, starts):
    fields = dict(ten_wrapnum=count[:, None], wrap_obj=np.zeros((len(count), 2 * mjm.nwrap), np.int32),
                  wrap_xpos=np.zeros((len(count), 2 * mjm.nwrap, 3), np.float32))
    for env, start in enumerate(starts):
        span = slice(start, start + obj.shape[1])
        size = len(fields['wrap_obj'][env, span])
        fields['wrap_obj'][env, span] = obj[env, :size]
        fields['wrap_xpos'][env, span] = xyz[env, :size]
    return fields


@pytest.mark.parametrize('backend', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('scenario,nenv', [('positive', 1), ('negative', 1), ('mixed', 7),
                                          ('swapped', 7), ('boundary', 129), ('idlers', 9)])
def test_local_records(backend, scenario, nenv, tmp_path, monkeypatch):
    from neuron_sim.rigid.tendons.spool_path_records import kernel as _spool_path_records
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from tests.support.mujoco_reference import kernel_compare

    mjm = mujoco.MjModel.from_xml_string(_SPOOL_IDLER_XML if scenario == 'idlers' else _SPOOL_XML)
    if scenario == 'idlers':
        poses = _spool_idler_qpos(nenv)
    else:
        poses = np.tile(mjm.qpos0, (nenv, 1))
        angles = np.array([2 * np.pi, -2 * np.pi, 2 * np.pi + .5])
        poses[:, 0] = -2 * np.pi if scenario == 'negative' else np.resize(angles, nenv)
        if scenario == 'swapped':
            poses[[0, 1]] = poses[[1, 0]]
    states, refs = _stage(mjm, poses)
    model = loader.put_model(mjm).cast(np.float32)
    data = loader.put_data(mjm, states, model, np.float32)
    numpy_ref = list(spool_path_records(model, data))
    kernel = _spool_path_records.build(model, (nenv + 127) // 128)
    assert kernel.sbuf_peak <= _conv.CAPACITY
    args, = kernel.batches(data)
    if backend == 'nki':
        with _testing.simulator_only():
            outputs = kernel.simulate_batch(*args)
    else:
        outputs, _, stats = compile_program(kernel, args, tmp_path)
    counts, objects, positions = outputs
    assert (counts.dtype, objects.dtype, positions.dtype) == (np.int32, np.int32, np.float32)
    batch = 128 * kernel.G
    counts = counts.reshape(batch, mjm.ntendon)[:nenv]
    objects = objects.reshape(batch, mjm.ntendon, -1)[:nenv]
    positions = positions.reshape(batch, mjm.ntendon, -1, 3)[:nenv]
    absent = sorted(set(range(mjm.ntendon)) - {tendon for tendon, *_ in numpy_ref})
    assert not np.any(counts[:, absent])
    if scenario == 'idlers':
        assert any(np.ptp(count) > 0 for _, _, _, count in numpy_ref)
    table = kernel_compare.metrics.CaseTolerances(kernel_compare.metrics.Tolerances.load(), {})
    segment = kernel_compare.seglib.Segment('spool_records', 'local path', '', '',
                                            writes=('ten_wrapnum', 'wrap_obj', 'wrap_xpos'))
    for index, (tendon, obj, xyz, count) in enumerate(numpy_ref):
        starts = [ref.ten_wrapadr[tendon] for ref in refs]
        snapshots = []
        for start, ref in zip(starts, refs, strict=True):
            ids = ref.wrap_obj.reshape(-1)
            site_rows = np.flatnonzero(ids[start:start + ref.ten_wrapnum[tendon]] == -1)
            stop = site_rows[1] + 1
            dense = dict(ten_wrapadr=np.array([start]), ten_wrapnum=np.array([stop], np.int32), wrap_obj=ids,
                         wrap_xpos=ref.wrap_xpos.reshape(-1, 3))
            snapshots.append(dict(dense=dense, wrap_allow=kernel_compare.metrics.tangent_allow(mjm, ref)))
        case = kernel_compare.runner.Case(segment, 'tendon', scenario, 'inline', '', nenv, 0, kernel.G, 1,
                                          mjm, mjm, [], snapshots, {})
        got = _as_fields(counts[:, tendon], objects[:, tendon], positions[:, tendon], mjm, starts)
        want = _as_fields(count, obj, xyz, mjm, starts)
        checks = kernel_compare.kernel_vs_reference(case, got, want, table)
        checks += kernel_compare.runner.compare(case, got, table, 'float32', 'float32')
        assert all(check.ok for check in checks), [check.line() for check in checks]
        if scenario in ('mixed', 'swapped') and index == 0:
            previous = int(scenario == 'swapped')
            assert count[previous] == count[2] == 4
            stale = got['wrap_xpos'].copy()
            stale[2, starts[2] + 1] = stale[previous, starts[previous] + 1]
            rejected = kernel_compare.kernel_vs_reference(case, {**got, 'wrap_xpos': stale}, want, table)
            assert not rejected[-1].ok


@pytest.mark.simulator
def test_second_run_to_pack_tendon_paths():
    from neuron_sim.rigid.tendons import pack_tendon_paths as _pack_tendon_paths
    from neuron_sim.rigid.tendons.spool_path_records import kernel as _spool_path_records
    from tests.support import kernel_contract_checks as _testing

    branch = '<pulley divisor="2"/><site site="anchor3"/><geom geom="drum0" turns="-1.5"/><site site="fixed"/>'
    xml = _SPOOL_XML.replace('<site site="load0"/>', '<site site="load0"/>' + branch, 1)
    mjm = mujoco.MjModel.from_xml_string(xml)
    model = loader.put_model(mjm)
    poses = np.tile(mjm.qpos0, (2, 1))
    poses[:, 0] = [2 * np.pi, -2 * np.pi]
    states, _ = _stage(mjm, poses)
    data = loader.put_data(mjm, states, model, np.float32)
    tendon = mjm.tendon('rope0').id
    first, second = [rec for rec in spool_path_records(model, data) if rec[0] == tendon]
    assert not np.array_equal(first[2], second[2])
    kernel = _spool_path_records.build(model, ordinal=1)
    args, = kernel.batches(data)
    with _testing.simulator_only():
        local = kernel.simulate_batch(*args)
        packer = _pack_tendon_paths.build(model, capacity=local[1].shape[2] // mjm.ntendon)
        address, number, ids, xyz = packer.simulate_batch(*local)
    _, want_obj, want_xyz, counts = second
    for env, count in enumerate(counts):
        assert address[env, 0, tendon, 0] == 0
        assert number[env, 0, tendon, 0] == number[env].sum() == count
        np.testing.assert_array_equal(ids[env, 0, :count, 0], want_obj[env, :count])
        _testing.assert_kernel_fields('tendon', '*', {'wrap_xpos': xyz[env, 0, :count]},
                                      {'wrap_xpos': want_xyz[env, :count]})
