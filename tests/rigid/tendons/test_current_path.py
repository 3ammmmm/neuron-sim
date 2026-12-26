"""C replay adapted from MuJoCo 4.1.0 src/engine/engine_core_smooth.c (mj_tendon, mj_rnePostConstraint)."""

import copy
import subprocess
from importlib.util import find_spec
from pathlib import Path

import mujoco
import numpy as np
import pytest

from tests.support import compiled
from tests.support import fixtures as testing
from neuron_sim.runtime.loader import put_model
from neuron_sim.rigid.tendons.spatial_tendon_body_force import spatial_tendon_body_force
from tests.scenarios import test_postconstraint_stale_wrap_point

model = test_postconstraint_stale_wrap_point.model


def _compile(kernel, args, folder):
    """Save the scheduled BIR just before code generation, not the frontend IR."""
    from nki import _config

    compile_trn2 = compiled.namespace()['compile_trn2']
    with _config.neuron_cc_flags('--internal-print-after=hbm_usage'):
        neff, first = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    work = folder / 'sg00'
    program, = work.glob('bir_debug.*after-hbm_usage*.json')
    driver = Path(find_spec('neuronxcc').origin).parent / 'starfish/bin/walrus_driver'

    def replay(inputs):
        for name, value in zip(kernel.reads, inputs, strict=True):
            np.save(work / f'{name}.npy', value)
        output = work / 'value_output_0-birsim.npy'
        output.unlink()
        subprocess.run([driver, '-i', program, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}',
                        f'--act-root-json={(work / "act_info.json").resolve()}'], cwd=work, check=True)
        return np.load(output)

    return first, replay


def _references(model, states):
    current = testing.staged(model, states, 'mj_rnePostConstraint')
    stale = []
    for snapshot, other in zip(states, reversed(states), strict=True):
        replay = copy.copy(snapshot)
        test_postconstraint_stale_wrap_point._points(replay)[:] = test_postconstraint_stale_wrap_point._points(other)
        mujoco.mj_rnePostConstraint(model, replay)
        stale.append(replay.cfrc_ext.copy())
    return np.stack([state.cfrc_ext for state in current]), np.stack(stale)


@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                      pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('initial', [0, 1], ids=['forward', 'reverse'])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_current_path(model, nenv, initial, compiled, tmp_path):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.rigid.tendons import tendon_wrench_current_path as _tendon_wrench_current_path
    from tests.support import kernel_contract_checks as _testing
    from tests.support.mujoco_reference.kernel_compare import metrics

    floor, tol = metrics.Tolerances.load().for_model('*').lookup('rne_postconstraint', 'cfrc_ext', 'float32')
    states = [test_postconstraint_stale_wrap_point._frame(model, offset) for offset in (-.2, .5)]
    reference, stale = _references(model, states)
    anchor = model.body('anchor').id
    assert reference[0, anchor, 2] != 0
    converted = put_model(model)
    group = (nenv + 127) // 128
    kernel = _tendon_wrench_current_path.build(converted, group)
    assert kernel is _tendon_wrench_current_path.build(converted, group)
    assert kernel.sbuf_peak <= _conv.CAPACITY
    names = ('ten_wrapadr', 'ten_wrapnum', 'wrap_obj', 'wrap_xpos', 'actuator_force', 'subtree_com')
    ports = [np.stack([getattr(state, name) for state in states]).astype(dtype)
             for name, dtype in zip(names, kernel.dtypes, strict=True)]
    numpy_ref = spatial_tendon_body_force(converted, *ports)
    replay = None
    for frame in (initial, 1 - initial):
        lanes = (np.arange(128 * group) % 2) ^ frame
        lanes[nenv:] = lanes[0]
        args = [port[lanes].reshape(shape) for port, shape in zip(ports, kernel.shapes, strict=True)]
        if not compiled:
            with _testing.simulator_only():
                out = kernel.simulate_batch(*args)
        elif replay is None:
            out, replay = _compile(kernel, args, tmp_path)
        else:
            out = replay(args)
        assert out.shape == (128, group, model.nbody, 6)
        actual = out.reshape(-1, model.nbody, 6)[:nenv]
        ids = lanes[:nenv]
        got = {'cfrc_ext': actual}
        _testing.assert_kernel_fields('rne_postconstraint', '*', got, {'cfrc_ext': numpy_ref[ids]})
        comparison = metrics.check_array('cfrc_ext', actual, reference[ids], floor, tol, np.float32)
        assert comparison.ok, comparison.line()
        torque = actual[:, anchor, 2]
        assert np.all(abs(torque - reference[ids, anchor, 2]) < abs(torque - stale[ids, anchor, 2]))
