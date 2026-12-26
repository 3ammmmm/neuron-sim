"""Trainium replay and fused CG start, before any line search."""

import json

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.types import DisableBit
from tests.solver.cg import test_cg_first_direction
from tests.runtime.test_launcher_behaviour import metrics
from tests.solver.cg import test_cg_start
from tests.solver.core.test_cg_warmstart_inputs import cg_warmstart_inputs

pytestmark = pytest.mark.chip


@pytest.fixture(scope='module')
def records(tmp_path_factory):
    from neuron_sim.runtime import device as _device

    runs = {}
    yield runs
    path = tmp_path_factory.getbasetemp() / 'cg_start_select.json'
    path.write_text(json.dumps(dict(target='trn2', core=_device._CORE, runs=runs), allow_nan=False, indent=2))


def _chip(model, kernel, args, nenv, records, label):
    from neuron_sim.runtime import device as _device

    group = kernel.G
    # Partition rows (128, G, ...) are staged as 128 * G environment rows under envs_per_partition=G.
    state = _device.DeviceData(128 * group, np.float32, {}, {}, {}, envs_per_partition=group)
    for name, value, shape, dtype in zip(kernel.input_names or kernel.reads, args, kernel.shapes, kernel.dtypes,
                                         strict=True):
        assert value.shape == shape and value.dtype == dtype
        if group > 1:
            assert shape[:2] == (128, group), (name, shape)
            value = np.ascontiguousarray(value.reshape(128 * group, *shape[2:]))
        state.fields[name] = (value.shape[1:], value.dtype)
        state.tensors[name] = [_device._upload_batch(value, name, None)]
    outputs = kernel.output_names or kernel.writes
    for name in outputs:
        width = make_constraint_layout(model).nefc_max if name in ('Jaref', 'Jv') else model.nv
        shape = (width, 1) if group > 1 else (1, width, 1)
        state.fields[name] = (shape, np.dtype(np.float32))
        state.tensors[name] = [None]
    launches = []
    _device._launch(model, state, kernel, launches)
    launch, = launches
    assert launch['executed'] == 'chip' and launch['kernel'] == kernel.segment and launch['seconds'] > 0
    assert state.written == set(outputs)
    actual = {name: _device.read_field(state, name).reshape(128 * kernel.G, -1)[:nenv] for name in outputs}
    assert all(np.isfinite(value).all() for value in actual.values())
    record = records[label] = dict(launch=launch, G=kernel.G, valid=nenv)
    for name in ('qacc', 'grad', 'search'):
        if name in actual:
            vectors, index = np.unique(actual[name], axis=0, return_inverse=True)
            record[name] = dict(vectors=vectors.tolist(), index=index.tolist())
    return actual


@pytest.mark.parametrize('swap', [False, True])
def test_start_replay(tmp_path, swap, records):
    from neuron_sim.solver.cg import cg_start_select as _cg_start_select

    path = tmp_path / 'start.npz'
    expected = test_cg_start.freeze(path, 129, swap)
    model, _, _ = cg_warmstart_inputs(np.float32)
    with np.load(path, allow_pickle=False) as packet:
        args = tuple(packet[key] for key in test_cg_start.PORTS)
    actual = _chip(model, _cg_start_select.build(model, 2), args, 129, records, f'cg_start-swap={swap}')
    test_cg_start.check(actual['qacc'], expected)


@pytest.fixture(scope='module', params=[False, True], ids=['enabled', 'disabled'])
def problem(request):
    return _problem(request.param)


def _problem(disabled):
    mjm = mujoco.MjModel.from_xml_string('''<mujoco><option solver="CG"/><worldbody>
      <body><joint type="slide" axis="1 0 0" name="base"/><geom mass="2" size=".1"/>
        <body pos="0 0 1"><joint type="slide" axis="1 0 0"/><geom mass="2" size=".1"/></body>
      </body></worldbody><equality><joint joint1="base" solimp=".5 .5 .01"/></equality></mujoco>''')
    if disabled:
        mjm.opt.disableflags |= int(DisableBit.WARMSTART)
    source = mujoco.MjData(mjm)
    source.qfrc_applied[0] = 4
    mujoco.mj_forward(mjm, source)
    return mjm, source, loader.put_model(mjm).cast(np.float32), metrics.Tolerances.load()


def _score(problem, qacc, search, grad=None):
    mjm, source, _, tols = problem
    results = metrics.check_cg_direction(mjm, source, qacc, None, None, None, 0., 'solve_cg@training',
                                         tols, 'kernel', search=search, grad=grad)
    assert {item.field for item in results} == ({'cg:search', 'cg:grad'} if grad is not None else {'cg:search'})
    assert all(item.ok for item in results), [item.line() for item in results]


@pytest.mark.parametrize('changed', [False, True])
@pytest.mark.parametrize('swap_grad', [False, True])
def test_first_direction_replay(tmp_path, changed, swap_grad, records):
    from neuron_sim.solver.cg import cg_first_direction as _cg_first_direction

    expected, matrix = test_cg_first_direction.freeze(tmp_path, 7, changed)
    case = _problem(False)
    model = case[2]
    with np.load(tmp_path / 'caller.npz', allow_pickle=False) as packet:
        args = [packet[key] for key in test_cg_first_direction.PORTS]
    if swap_grad:
        args[0], args[1] = args[1], args[0]
    label = f'first_direction-changed={changed}-swap_grad={swap_grad}'
    actual = _chip(model, _cg_first_direction.build(model), args, 7, records, label)
    with np.load(tmp_path / 'control.npz', allow_pickle=False) as control:
        starts = control['qacc']
    records[label]['control_qacc'] = starts.tolist()
    if not swap_grad:
        test_cg_first_direction.check(actual['grad'], actual['search'], expected, matrix)
    for start, direction, grad in zip(starts, actual['search'], actual['grad'], strict=True):
        if swap_grad:
            with pytest.raises(AssertionError, match='cg:search'):
                _score(case, start, direction)
        else:
            _score(case, start, direction, grad)


def _joint(problem, warm, records, label):
    from neuron_sim.solver.cg import cg_first_search_entry as _cg_first_search_entry

    mjm, source, model, _ = problem
    nenv = len(warm)
    data = loader.put_data(mjm, [source] * nenv, model, np.float32)
    data = data.replace(qacc_warmstart=np.column_stack((warm, -warm)))
    kernel = _cg_first_search_entry.build(model, (nenv + 127) // 128)
    args, = kernel.batches(data)
    disabled = bool(model.opt.disableflags & DisableBit.WARMSTART)
    actual = _chip(model, kernel, args, nenv, records, f'{label}-disabled={disabled}')
    warm_cost = (warm - 2)**2 + warm**2
    use_warm = (warm_cost <= 4) & (not disabled)
    expected = np.where(use_warm[:, None], data.qacc_warmstart, data.qacc_smooth)
    np.testing.assert_array_equal(actual['qacc'], expected, strict=True)
    for start, direction in zip(actual['qacc'], actual['search'], strict=True):
        _score(problem, start, direction)
    return actual


def test_zero_or_disabled(problem, records):
    result = _joint(problem, np.array([1.], np.float32), records, 'optimum')
    if problem[2].opt.disableflags & DisableBit.WARMSTART:
        assert np.any(result['search'])
    else:
        assert not np.any(result['search'])


def test_independent_tail(problem, records):
    warm = np.resize(np.array([.5, 3.5, 1.], np.float32), 129)
    base = _joint(problem, warm, records, 'mixed')
    warm[-1] = 3.5
    variant = _joint(problem, warm, records, 'tail-rejected')
    disabled = problem[2].opt.disableflags & DisableBit.WARMSTART
    for name in ('qacc', 'search'):
        changed = np.flatnonzero(np.any(base[name] != variant[name], axis=1))
        np.testing.assert_array_equal(changed, [] if disabled else [128])
