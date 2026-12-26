"""Compare both physical backends with the multi-path reference and with the same frame of mj_tendon.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.rigid.tendons.tendon_multi_path import tendon_multi_path
from neuron_sim.rigid.tendons.tendon_path_slice.reference import tendon_path_slice
from tests.rigid.tendons.test_multi_path import _frames
from tests.rigid.tendons.test_tendon import _MOVING, _SLIDE

_TANGENT = _SLIDE.replace('size=".2 .1"', 'size=".25 .1"').replace('</worldbody>', '''
    <site name="right" pos="2 .25 0"/><site name="left" pos="-1 .25 0"/></worldbody>''').replace('</tendon>', '''
    <spatial><site site="right"/><geom geom="c2" sidesite="s2"/>
    <geom geom="c1" sidesite="s1"/><site site="left"/></spatial></tendon>''')


def _reference(state, tendon):
    return tendon_path_slice(state.ten_wrapadr[None], state.ten_wrapnum[None], state.wrap_obj[None],
                             state.wrap_xpos[None], 0, tendon)


def _fields(ids, xyz):
    return {'ten_wrapnum': np.asarray([len(ids)], np.int32), 'wrap_obj': ids, 'wrap_xpos': xyz}


@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                      pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('nenv', [1, 2, 7, 129])
def test_current_pose(nenv, compiled, tmp_path, monkeypatch):
    from neuron_sim.rigid.tendons import multiwrap_path as _multiwrap_path
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from tests.support.mujoco_reference.kernel_compare import metrics

    xml = {1: _MOVING, 2: _TANGENT}.get(nenv, _SLIDE)
    offsets = {1: [.08123456789], 2: [0., .08123456789]}.get(nenv, [0., .08123456789, -.5, .4])
    scene, model, pose, states = _frames(xml, offsets, np.float32)
    order = np.arange(nenv) % len(states)
    order[-1] = len(states) - 1
    data = loader.put_data(scene, [states[idx] for idx in order], model, np.float32)
    kernel = _multiwrap_path.build(model, (nenv + 127) // 128)
    assert kernel.sbuf_peak <= _conv.CAPACITY
    args, = kernel.batches(data)
    if compiled:
        from tests.support.compiled import namespace

        compile_trn2 = namespace()['compile_trn2']
        artifact, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
        assert Path(artifact).stat().st_size > 0
    else:
        with _testing.simulator_only():
            outputs = kernel.simulate_batch(*args)

    stride = 2 + 2 * (model.tendon_num[0] - 2)
    shapes = ((stride * model.ntendon, 1), (stride * model.ntendon, 3), (model.ntendon, 1))
    for out, shape, dtype in zip(outputs, shapes, (np.int32, np.float32, np.int32), strict=True):
        assert out.shape == (128, kernel.G, *shape) and out.dtype == dtype
    obj, xpos, count = (out.reshape(-1, *shape)[:nenv] for out, shape in zip(outputs, shapes, strict=True))
    if nenv == 1:
        assert not count[:, 1:].any()
    bounds = metrics.Tolerances.load().for_model('*')
    errors = np.zeros(2)
    for idx, state in enumerate(states):
        numpy_ref = _fields(*tendon_multi_path(model, pose, idx, 0))
        reference = _fields(*_reference(state, 0))
        for env in np.flatnonzero(order == idx):
            size = count[env, 0, 0]
            got = {'ten_wrapnum': count[env, 0], 'wrap_obj': obj[env, :size, 0], 'wrap_xpos': xpos[env, :size]}
            _testing.assert_kernel_fields('tendon', '*', got, numpy_ref)
            for name in ('ten_wrapnum', 'wrap_obj'):
                np.testing.assert_array_equal(got[name], reference[name])
            check = metrics.check_array('wrap_xpos', got['wrap_xpos'], reference['wrap_xpos'],
                                        *bounds.lookup('tendon', 'wrap_xpos', 'float32'), np.float32)
            assert check.ok, check.line()
            errors = np.maximum(errors, [abs(got['wrap_xpos'] - target['wrap_xpos']).max()
                                         for target in (numpy_ref, reference)])
    if nenv == 2:
        for env, state in enumerate(states):
            size = count[env, 1, 0]
            assert 2 <= size <= stride
            actual = _fields(obj[env, stride:stride + size, 0], xpos[env, stride:stride + size])
            numpy_ref = _fields(*tendon_multi_path(model, pose, env, 1))
            reference = _fields(*_reference(state, 1))
            if env == 0:
                _check_tangencies(scene, state, actual, numpy_ref, reference)
            else:
                _testing.assert_kernel_fields('tendon', '*', actual, numpy_ref)
                testing.assert_fields(actual, reference, 'tendon', dtype=np.float32)
    if nenv >= 7:
        first, second = (scene.geom(name).id for name in ('c1', 'c2'))
        for env, contacts in enumerate(((first, second), (first, second), (first,), (second,))):
            np.testing.assert_array_equal(obj[env, :count[env, 0, 0], 0], [-1, *np.repeat(contacts, 2), -1])
        np.testing.assert_array_equal(xpos[0, [0, 5]], xpos[1, [0, 5]])
        assert np.all(np.any(xpos[0, 3:5] != xpos[1, 3:5], axis=1))


def _check_tangencies(scene, state, *paths):
    """On the common tangent, either circle may contribute a coincident pair, never a detour."""
    from tests.support import kernel_contract_checks as _testing

    right, left = (state.site_xpos[scene.site(name).id] for name in ('right', 'left'))
    circles = [scene.geom(name).id for name in ('c2', 'c1')]
    candidates = []
    for mask in range(4):
        touched = [geom for bit, geom in enumerate(circles) if mask & (1 << bit)]
        ids = np.array([-1, *np.repeat(touched, 2), -1], dtype=np.int32)
        contacts = [[state.geom_xpos[geom, 0], right[1], right[2]] for geom in np.repeat(touched, 2)]
        candidates.append(_fields(ids, np.array([right, *contacts, left], dtype=np.float32)))
    for path in paths:
        matches = [candidate for candidate in candidates if np.array_equal(path['wrap_obj'], candidate['wrap_obj'])]
        assert len(matches) == 1
        got = {name: value.astype(matches[0][name].dtype) for name, value in path.items()}
        _testing.assert_kernel_fields('tendon', '*', got, matches[0])


@pytest.mark.parametrize('xml,offsets', [(_SLIDE, [0., .08123456789, -.5, .4]), (_TANGENT, [0., .08123456789])],
                         ids=['slide', 'tangent'])
def test_float64_c_order(xml, offsets):
    _, model, pose, states = _frames(xml, offsets, np.float64)
    for env, state in enumerate(states):
        for tendon in range(model.ntendon):
            testing.assert_fields(_fields(*tendon_multi_path(model, pose, env, tendon)),
                                  _fields(*_reference(state, tendon)), 'tendon', dtype=np.float64)


@pytest.mark.simulator
def test_borrowed_pose_tiles():
    from neuron_sim.rigid.tendons import multiwrap_path as _multiwrap_path
    from neuron_sim.runtime import conv as _conv

    _, model, _, _ = _frames(_MOVING, [0.], np.float32)
    cx = _conv.Context(1)
    inputs = (cx.temp(model.nsite, 3), cx.temp(model.ngeom, 3), cx.temp(model.ngeom, 9))
    borrowed = cx.live
    for _ in range(2):
        for tile in _multiwrap_path.emit(cx, model, *inputs):
            cx.release(tile)
        assert cx.live == borrowed and all(tile.slot not in cx.free for tile in inputs)
    assert cx.instructions['DMA'] == 0
