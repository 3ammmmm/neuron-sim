"""Run both actual schedules on the same float32 poses, including the tail pair.
"""

from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import flags, loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.core.contact_assemble import reference as numpy_ref
from tests.contact.core.test_contact_assemble import _plane
from tests.support.segment_chip_measure import harness_path, metrics, mjref

XML = 'model/humanoid/humanoid.xml'
CASES = ('humanoid', 'mujoco_humanoid', 'boxstack', 'sensor', 'convex')
FIELDS = numpy_ref.BINDING.writes[5:]


def scene(name):
    if name == 'mujoco_humanoid' and not Path(XML).is_file():
        pytest.skip('needs model/humanoid/humanoid.xml of the MuJoCo source tree')
    source = mujoco.MjModel.from_xml_path(XML) if name == 'mujoco_humanoid' else testing.model(name)
    model = loader.put_model(source).cast(np.float32)
    layout = make_contact_layout(model)
    if name == 'mujoco_humanoid':
        assert source.opt.disableflags == 0
        assert (layout.npair, layout.ncand, layout.ncon_max) == (159, 273, 273)
        assert [(family.name, family.pairs.stop - family.pairs.start, family.slots.stop - family.slots.start)
                for family in layout.families] == [('plane_sphere', 3, 3), ('plane_capsule', 16, 32),
                                                  ('sphere_sphere', 3, 3), ('sphere_capsule', 39, 39),
                                                  ('capsule_capsule', 98, 196)]
    elif name == 'humanoid':
        assert layout.ncand == 8
    return mjref.round_model_f32(source), model


def frame(name, source, model, size):
    state = mujoco.MjData(source)
    mujoco.mj_kinematics(source, state)
    data = loader.make_data(model, size, np.float32)
    pos = np.repeat(state.geom_xpos[None], size, axis=0).astype(np.float32)
    mat = np.repeat(state.geom_xmat.reshape(1, -1, 3, 3), size, axis=0).astype(np.float32)
    pos[:, 1:, 2] -= .01
    pos[1::2, 1:, 2] += .125
    if name == 'convex':
        pos[::2, 3:5, 0] += 2
        pos[::2, 3:5, 2] = (.19, .45)
    if name == 'mujoco_humanoid':
        first, second = make_contact_layout(model).pair_geom[-1]
        pos[::2, first] = (0, 0, 10)
        pos[::2, second] = (.04, 0, 10)
        mat[::2, [first, second]] = np.eye(3)
    return data.replace(geom_xpos=pos, geom_xmat=mat, flags=data.flags + 1,
                        overflow_count=data.overflow_count + 3, ncon=data.ncon + 7)


@harness_path()
def check(name, source, data, got, level='kernel'):
    state = mujoco.MjData(source)
    mujoco.mj_kinematics(source, state)
    records, replay = [], []
    for pos, mat in zip(data.geom_xpos, data.geom_xmat, strict=True):
        state.geom_xpos[:] = pos
        state.geom_xmat[:] = mat.reshape(-1, 9)
        mujoco.mj_collision(source, state)
        records.append(mjref.contacts(source, state))
        replay.append(metrics.replay32_source(source, pos.copy(), mat.reshape(-1, 9).copy(), records[-1]))
    rules = metrics.Tolerances.load().for_model('humanoid' if name == 'mujoco_humanoid' else name)
    match = metrics.match_contacts(source, records, got, 'contact_assemble', rules, level, np.float32,
                                   params=True, replay=replay)
    for result in match.results:
        assert result.ok, result.line()
    for field in ('flags', 'overflow_count'):
        np.testing.assert_array_equal(got[field], getattr(data, field))
    np.testing.assert_array_equal(got['ncon'], (got['contact_cand'] >= 0).sum(axis=1))
    if name == 'convex':
        mesh = (got['contact_geom'] == (3, 4)).all(axis=-1)
        assert np.all((mesh & (got['contact_cand'] >= 0))[::2].any(axis=1))
    if name == 'mujoco_humanoid':
        for index in (271, 272):
            assert np.all((got['contact_cand'][::2] == index).any(axis=1))
    return {item.field: float(item.err) for item in match.results if item.n}


def compare(name, source, data, outputs):
    errors = [check(name, source, data, got) for got in outputs]
    baseline, fused = outputs
    bits = {key: baseline[key].tobytes() == fused[key].tobytes() for key in FIELDS}
    assert all(bits.values()), bits
    return dict(bitwise=bits, kernel_errors=errors)


def simulate(name, source, model, compiled):
    from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble
    from neuron_sim.runtime.fused import fused_collision

    data = frame(name, source, model, 7)
    plans = (contact_assemble._build(model, 1, resident=True), fused_collision.build(model))
    leaf, = plans[1].steps
    assert leaf.output_names == FIELDS and leaf.input_names == fused_collision.BINDING.reads
    assert leaf.sbuf_peak == leaf.live_peak
    from tests.support.compiled import compile_trn2

    def launch(kernel, *args):
        if not compiled:
            return kernel.simulate_batch(*args)
        with TemporaryDirectory() as folder:
            neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=folder, simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            return outputs

    results = []
    for schedule in plans:
        state = schedule.run(data, launch)
        results.append({key: getattr(state, key) for key in FIELDS})
    return dict(peaks=[[step.live_peak for step in schedule.steps] for schedule in plans],
                **compare(name, source, data, results))


@pytest.mark.simulator
@pytest.mark.parametrize('name', CASES)
@pytest.mark.parametrize('compiled', (False, pytest.param(True, marks=pytest.mark.compiled)))
def test_collision(name, compiled):
    simulate(name, *scene(name), compiled)


@pytest.mark.parametrize('name', CASES)
def test_float32(name):
    from neuron_sim.contact.core.contact_assemble import reference as numpy_ref

    source, model = scene(name)
    data = frame(name, source, model, 7)
    state = numpy_ref.run(model, data)
    check(name, source, data, {key: getattr(state, key) for key in FIELDS}, 'float32')


@pytest.mark.simulator
def test_capacity():
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.runtime.fused import fused_collision

    _, model = scene('humanoid')
    with pytest.raises(_conv.CapacityError, match='candidates=8'):
        fused_collision.build(model, 4096)


@pytest.mark.simulator
def test_empty():
    from neuron_sim.runtime.fused import fused_collision

    source, model = scene('pendula')
    data = frame('pendula', source, model, 1)
    schedule = fused_collision.build(model)
    assert not schedule.steps and schedule.simulate(data) is data
    assert not fused_collision.build_resident(model).steps


@pytest.mark.simulator
def test_capped_padding():
    from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble
    from neuron_sim.runtime.fused import fused_collision

    model, sample = _plane(3, cap=2)
    data = loader.make_data(model, 129, np.float32)
    data = data.replace(**{key: np.repeat(getattr(sample, key)[:1], 129, axis=0)
                           for key in ('geom_xpos', 'geom_xmat', 'flags', 'overflow_count')})
    baseline = contact_assemble._build(model.cast(np.float32), 1, resident=True).simulate(data)
    fused = fused_collision.build(model).simulate(data)
    assert np.all(fused.ncon == 2)
    np.testing.assert_array_equal(fused.flags, data.flags | (1 << flags.bit('CONTACT_OVERFLOW')))
    expected = data.overflow_count.copy()
    expected[:, flags.counter_index('contact_overflow')] += 1
    np.testing.assert_array_equal(fused.overflow_count, expected)
    for key in FIELDS:
        np.testing.assert_array_equal(getattr(baseline, key), getattr(fused, key))
