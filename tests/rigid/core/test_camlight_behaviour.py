"""A fixed camera consumes the current frame's resident FK tiles."""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.rigid.core.camlight import reference as reference_camera
from neuron_sim.rigid.core.kinematics import reference as reference_fk

FIELDS = ('cam_xpos', 'cam_xmat')
XML = '''<mujoco><worldbody><body><freejoint/><geom size="0.2"/>
  <camera mode="fixed" pos=".3 -.2 .4" euler="20 30 -15"/>
</body></worldbody></mujoco>'''


def _caller(model):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.rigid.core.camlight import kernel as camlight
    from neuron_sim.rigid.core.kinematics import kernel as kinematics

    cx = _conv.Context(1)
    layout = loader.make_data(model, 1, np.float32)
    for name in ('qpos', *kinematics.BINDING.writes, *FIELDS):
        field = getattr(layout, name)
        if field.size:
            cx.fields[name] = cx.temp(field.shape[1], field.size // field.shape[1])

    loads = []

    def constant(rows):
        rows = rows.reshape(len(rows), -1)
        tile = cx.temp(*rows.shape)
        loads.append((tile.slot, np.broadcast_to(rows, cx.shapes[tile.slot]).copy()))
        return tile

    fk = {name: constant(getattr(model, name)) for name in (
        'body_pos', 'body_quat', 'body_ipos', 'body_iquat', 'jnt_pos', 'jnt_axis',
        'qpos0', 'geom_pos', 'geom_quat', 'site_pos', 'site_quat') if len(getattr(model, name))}
    mount = {key: constant(rows) for key, rows in camlight.coefficients(model).items()}
    kinematics.emit(cx, model, fk)
    camlight.emit(cx, model, mount)
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    input_slot = cx.fields['qpos'].slot
    outputs = tuple(cx.fields[name].slot for name in FIELDS)

    @nki.jit
    def camera_kernel(qpos):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        nisa.dma_copy(dst=slots[input_slot], src=qpos)
        for slot, rows in loads:
            nisa.dma_copy(dst=slots[slot], src=nl.shared_constant(rows))
        _conv.execute_ops(slots, ops)
        results = []
        for slot in outputs:
            result = nl.ndarray(shapes[slot], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[slot])
            results.append(result)
        return tuple(results)

    cx.instructions['DMA'] += 1 + len(loads) + len(outputs)
    return _conv.Kernel('camlight_behaviour', ('qpos',), FIELDS, 1, cx.instructions, cx.peak,
                        camera_kernel, (shapes[input_slot],))


@pytest.fixture(scope='module')
def rig():
    mjm = mujoco.MjModel.from_xml_string(XML)
    model = loader.put_model(mjm).cast(np.float32)
    return mjm, model, _caller(model)


def _run(level, kernel, data, folder, monkeypatch):
    from tests.support import kernel_contract_checks as _testing

    if level == 'nki':
        with _testing.simulator_only():
            result = kernel.simulate(data)
        return {name: getattr(result, name) for name in FIELDS}

    from tests.support.compiled import compile_trn2

    pieces = {name: [] for name in FIELDS}
    for index, args in enumerate(kernel.batches(data)):
        neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder / str(index)),
                                     simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        for name, tile in zip(FIELDS, outputs, strict=True):
            pieces[name].append(tile.reshape(128, *getattr(data, name).shape[1:]))
    return {name: np.concatenate(parts)[:data.nenv] for name, parts in pieces.items()}


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('compiled', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('motion,nenv', [('translate', 1), ('rotate', 7), ('combined', 129)])
def test_current_frame(rig, level, motion, nenv, tmp_path, monkeypatch):
    from tests.support import kernel_contract_checks as _testing

    mjm, model, kernel = rig
    data = loader.make_data(model, nenv, np.float32)
    previous = reference_camera.run(model, reference_fk.run(model, data))
    phase = np.linspace(.4, 1.3, nenv, dtype=np.float32)
    qpos = data.qpos.copy()
    if motion != 'rotate':
        qpos[:, :3] += phase[:, None] * np.array([1., -.5, .75], np.float32)
    if motion != 'translate':
        qpos[:, 3] = np.cos(phase / 2)
        qpos[:, 6] = np.sin(phase / 2)
    current = data.replace(qpos=qpos)
    numpy_ref = reference_camera.run(model, reference_fk.run(model, current))
    states = []
    for pose in qpos:
        state = mujoco.MjData(mjm)
        state.qpos[:] = pose
        mujoco.mj_kinematics(mjm, state)
        mujoco.mj_camlight(mjm, state)
        states.append(state)
    reference = loader.put_data(mjm, states, model, np.float64)
    want = {name: getattr(reference, name) for name in FIELDS}
    got = _run(level, kernel, current, tmp_path, monkeypatch)
    _testing.assert_kernel_fields('camlight', '*', got, {name: getattr(numpy_ref, name) for name in FIELDS})
    testing.assert_fields(got, want, 'camlight', '*', np.float32)
    for name in (FIELDS[:1] if motion == 'translate' else FIELDS):
        with pytest.raises(AssertionError, match=rf'^{name}: '):
            testing.assert_fields({name: getattr(previous, name)}, {name: want[name]}, 'camlight', '*', np.float32)
