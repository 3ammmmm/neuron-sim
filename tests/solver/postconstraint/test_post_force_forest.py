"""Replay the two-root load experiments on resident tiles."""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.rigid.core.postconstraint_body_wrench import postconstraint_body_wrench
from neuron_sim.solver.postconstraint.postconstraint_force_scan.reference import postconstraint_force_scan
from tests.solver.postconstraint.test_postconstraint_two_roots import _LOAD, _TREE


def _run(kernel, fields, compiled, artifacts):
    import nki

    from tests.support import kernel_contract_checks as _testing

    count = len(fields['xfrc_applied'])
    lanes = np.arange(128 * kernel.G) % count
    args = [fields[name][lanes].reshape(shape) for name, shape in zip(kernel.reads, kernel.shapes, strict=True)]
    if compiled:
        from tests.support.compiled import compile_trn2

        artifacts.mkdir()
        neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(artifacts), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    else:
        with _testing.simulator_only():
            outputs = nki.simulate(kernel.function)(*args)
    result = {}
    for name, output in zip(kernel.writes, outputs, strict=True):
        assert output.shape == args[0].shape
        result[name] = output.reshape(-1, *output.shape[2:])[:count]
    return result


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('nenv,body', [(1, 'right_tip'), (7, 'left_tip'), (129, 'right_tip'), (1, 'left')])
def test_forest(nenv, body, compiled, tmp_path, monkeypatch):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.postconstraint import post_force_forest as _post_force_forest
    from tests.support import kernel_contract_checks as _testing
    from tests.support.mujoco_reference.kernel_compare import metrics

    scene = mujoco.MjModel.from_xml_string(_TREE)
    model = loader.put_model(scene).cast(np.float32)
    target = scene.body(body).id
    root = model.body_rootid[target]
    state = mujoco.MjData(scene)
    mujoco.mj_forward(scene, state)
    assert state.ncon == state.nefc == scene.ntendon == 0
    state.xfrc_applied[0] = _LOAD
    base, = testing.staged(scene, [state], 'mj_rnePostConstraint')
    kernel = _post_force_forest.build(model, (nenv + 127) // 128)
    assert kernel.sbuf_peak <= _conv.CAPACITY
    rules = metrics.Tolerances.load().for_model('two_roots')
    previous = {}
    for loaded in (False, True):
        states = testing.staged(scene, [base] * nenv)
        if loaded:
            for lane, source in enumerate(states):
                source.xfrc_applied[target] = np.asarray(_LOAD) * (-1)**lane * (1 + lane / 128)
        fields = {name: np.stack([getattr(source, name) for source in states], dtype=np.float32)
                  for name in kernel.reads}
        actual = _run(kernel, fields, compiled, tmp_path / str(loaded))
        force, torque = np.split(fields['xfrc_applied'], 2, axis=-1)
        arm = fields['xipos'] - fields['subtree_com'][:, model.body_rootid]
        external = np.concatenate((torque + np.cross(arm, force), force), axis=-1)
        external[:, 0] = 0
        net = postconstraint_body_wrench(fields['cinert'], fields['cvel'], fields['cacc'], external)
        numpy_ref = dict(cfrc_ext=external, cfrc_int=postconstraint_force_scan(model, net))
        _testing.assert_kernel_fields('rne_postconstraint', 'two_roots', actual, numpy_ref)

        references = testing.staged(scene, states, 'mj_rnePostConstraint')
        for name, value in actual.items():
            reference = np.stack([getattr(source, name) for source in references])
            bounds = rules.lookup('rne_postconstraint', name, 'float32')
            checked = metrics.check_array(name, value, reference, *bounds, np.float32)
            assert checked.ok and checked.n == reference.size, checked.line()
            if loaded:
                before, ref_before = previous[name]
                delta, want = value - before, reference - ref_before
                checked = metrics.check_array(name, delta, want, *bounds, np.float32)
                assert checked.ok and checked.n == want.size, checked.line()
                np.testing.assert_array_equal(delta, want, err_msg=f'{name}: exact two-root wrench delta')
                unchanged = (model.body_rootid != root) & (np.arange(model.nbody) != 0)
                np.testing.assert_array_equal(delta[:, unchanged], 0)
                path = [target, root] if name == 'cfrc_int' and target != root else [target]
                assert np.all(np.any(delta[:, path] != 0, axis=-1))
            else:
                previous[name] = value, reference
