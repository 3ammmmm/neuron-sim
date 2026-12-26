"""Replay current poses against complete reference path records and independently sliced C paths.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.rigid.tendons.tendon_site_path import tendon_site_path
from tests.rigid.tendons.test_tendon_site_path import _frame

SCENE = """<mujoco><worldbody><body><joint name="base" type="slide" axis="1 0 0"/>
  <geom name="guide" size=".1"/><site name="turn" pos=".2 .5 -.3"/><site name="start" pos="-1 .2 .1"/>
  <body><joint type="slide" axis="0 1 0"/><geom size=".1"/><site name="end" pos="1 .3 -.2"/></body>
  </body></worldbody><tendon>
  <spatial><site site="end"/><site site="start"/></spatial>
  <fixed><joint joint="base" coef="1"/></fixed>
  <spatial><site site="start"/><geom geom="guide"/><site site="end"/></spatial>
  <spatial><site site="start"/><site site="turn"/><site site="end"/></spatial>
  </tendon></mujoco>"""


def _run(kernel, args, backend, folder):
    if backend == 'nki':
        from tests.support import kernel_contract_checks as _testing

        with _testing.simulator_only():
            return kernel.simulate_batch(*args)
    from tests.support import compiled

    compile_trn2 = compiled.namespace()['compile_trn2']
    folder.mkdir()
    neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    return outputs


@pytest.mark.parametrize('backend', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_current_paths(backend, nenv, tmp_path, monkeypatch):
    from neuron_sim.rigid.tendons import direct_site_path as _direct_site_path
    from neuron_sim.runtime import conv as _conv
    from tests.support.mujoco_reference.kernel_compare import metrics

    tolerances = metrics.Tolerances.load().for_model('*')

    def check(name, actual, reference, level):
        bounds = (0., 0.) if reference.dtype.kind == 'i' else tolerances.lookup('tendon', name, level)
        result = metrics.check_array(name, actual, reference, *bounds, np.float32)
        assert result.ok, result.line()

    scene = mujoco.MjModel.from_xml_string(SCENE)
    model = loader.put_model(scene).cast(np.float32)
    kernel = _direct_site_path.build(model, (nenv + 127) // 128)
    assert kernel.reads == ('site_xpos',) and kernel.sbuf_peak <= _conv.CAPACITY
    poses = np.random.default_rng(182).uniform(-.5, .5, (nenv, 2))
    changed = poses.copy()
    changed[-1, 1] += .875
    swapped = changed.copy()
    swapped[[0, -1]] = changed[[-1, 0]]
    previous = None
    for number, current in enumerate((poses, changed, swapped) if nenv > 1 else (poses, changed)):
        states = [_frame(scene, pose, np.float32) for pose in current]
        data = loader.put_data(scene, states, model, np.float32)
        numpy_ref = tendon_site_path(model, data)
        args, = kernel.batches(data)
        outputs = _run(kernel, args, backend, tmp_path / str(number))
        records = []
        for name, output, ref, width in zip(('wrap_obj', 'wrap_xpos', 'ten_wrapnum'), outputs, numpy_ref,
                                            (1, 3, 1), strict=True):
            assert output.dtype == ref.dtype
            assert output.shape == (128, kernel.G, ref[0].size // width, width)
            actual = output.reshape(-1, *ref.shape[1:])[:nenv]
            check(name, actual, ref, 'kernel')
            records.append(actual)
        obj, xpos, count = records
        for env, state in enumerate(states):
            for tendon in (0, 3):
                start, size = state.ten_wrapadr[tendon], state.ten_wrapnum[tendon]
                span = slice(start, start + size)
                assert count[env, tendon] == size
                points = xpos[env, tendon, :size]
                check('wrap_obj', obj[env, tendon, :size], state.wrap_obj.reshape(-1)[span], 'float32')
                check('wrap_xpos', points, state.wrap_xpos.reshape(-1, 3)[span], 'float32')
                length = np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
                check('ten_length', length[None], state.ten_length[tendon:tendon + 1], 'float32')
        if number == 1:
            np.testing.assert_array_equal(xpos[:-1], previous[:-1])
            np.testing.assert_array_equal(xpos[-1, 3, :2], previous[-1, 3, :2])
            assert xpos[-1, 3, 2, 1] != previous[-1, 3, 2, 1]
        elif number == 2:
            np.testing.assert_array_equal(xpos[[0, -1]], previous[[-1, 0]])
            np.testing.assert_array_equal(xpos[1:-1], previous[1:-1])
        previous = xpos


@pytest.mark.parametrize('backend', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('fixed', [True, False], ids=['fixed-only', 'no-tendons'])
def test_empty_paths(backend, fixed, tmp_path):
    from neuron_sim.rigid.tendons import direct_site_path as _direct_site_path

    tendon = '<tendon><fixed><joint joint="j" coef="2"/></fixed></tendon>' if fixed else ''
    scene = mujoco.MjModel.from_xml_string(f'<mujoco><worldbody><body><joint name="j"/><geom size=".1"/>'
                                           f'</body></worldbody>{tendon}</mujoco>')
    model = loader.put_model(scene)
    kernel = _direct_site_path.build(model)
    state = mujoco.MjData(scene)
    mujoco.mj_forward(scene, state)
    data = loader.put_data(scene, [state], model, np.float32)
    expected = tendon_site_path(model, data)
    names = tuple(name for name, ref in zip(kernel.writes, expected, strict=True) if ref.size)
    assert kernel.output_names == (names or ('_empty',))
    args, = kernel.batches(data)
    output, = _run(kernel, args, backend, tmp_path / 'empty')
    if fixed:
        assert output.shape == (128, 1, 1, 1) and output.dtype == np.int32
        np.testing.assert_array_equal(output[:, 0, :, 0], np.broadcast_to(expected[2], (128, 1)))
    else:
        np.testing.assert_array_equal(output, 0.)
