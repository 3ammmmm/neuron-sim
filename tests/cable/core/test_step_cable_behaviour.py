"""Public Sim with a real cable advance, including compiled physical batches."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim import ops
from neuron_sim.runtime import launcher, step_extension
from neuron_sim.cable.core import step_cable
from neuron_sim.sim import Sim
from neuron_sim.cable.core import cable_step_state as schema
from tests.support.chip_probe import resources
from tests.cable.core import test_cable_step_entry as cases
from tests.constraint.core.test_efc_jac import compile_program

XML = f'''<mujoco><option timestep="{cases.DT}" gravity="0 0 0"/>
<custom><numeric name="cable_ncable" data="1"/><numeric name="cable_capacity" data="5"/></custom>
<worldbody><body><joint type="slide"/><geom size="0.1" mass="1"/></body></worldbody></mujoco>'''


@pytest.fixture(scope='module', params=['nki', 'trn2'])
def backend(request, tmp_path_factory):
    from nki import _config
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.cable.core import cable_step_entry as entry
    original = _conv.Kernel.simulate_batch
    launches = []

    def execute(kernel, *args):
        if kernel.segment != entry.BINDING.segment:
            return original(kernel, *args)
        launches.append(kernel.segment)
        if request.param == 'nki':
            return original(kernel, *args)
        folder = tmp_path_factory.mktemp('step_cable')
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            outputs, seconds, _ = compile_program(kernel, args, folder)
        assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
        report = resources(folder)
        assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        return outputs

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_conv.Kernel, 'simulate_batch', execute)
        yield launches
    launcher.set_recorder(None)


def _records():
    from neuron_sim.cable.core import cable_step_entry as entry
    return [record for record in launcher.last_run()['steps'] if record['segment'] == entry.BINDING.segment]


@pytest.fixture(scope='module', params=[1, 7, 129])
def trajectory(backend, request):
    from tests.support import kernel_contract_checks as _testing
    count = request.param
    sim = Sim(XML, count, 'sim')
    sim.write(qvel=np.full((count, 1), 0.5, np.float32))
    previous = None
    frames = []
    for frame in range(4):
        if frame < 3:
            target, controls = cases.inputs(count, frame, previous)
        else:
            target = previous
            controls = controls | {'speed': 0.125}
        expected = cases.reference(target, controls, previous)
        if frame == 0:
            cable = step_cable.enable(sim, target, cases.MATERIALS, **controls)
        elif frame == 3:
            cable.prepare(speed=controls['speed'])
        else:
            cable.prepare(target, **controls)
        before = len(backend)
        if frame == 1:
            state = step_extension.read_state(sim)
            sim.step(0)
            sim.forward()
            assert not _records()
            for name, value in step_extension.read_state(sim).items():
                equal(value, state[name])
        with _testing.simulator_only():
            sim.step()
        assert len(backend) - before == (count + 127) // 128
        record, = _records()
        assert record['kernel_module'] == ops.label('cable_step_entry', 'kernel')
        assert record['device'] == 'sim' and record['executed'] == 'simulator'
        names = [item['segment'] for item in launcher.last_run()['steps']]
        assert names[-2:] == ['integrate_euler', 'cable_step_entry']
        rigid = sim.read('qpos', 'qvel', 'time')
        equal(rigid['time'], (frame + 1) * cases.DT)
        equal(rigid['qpos'], (frame + 1) * cases.DT * 0.5)
        equal(rigid['qvel'], 0.5)
        actual = cable.read()
        frames.append((actual, expected))
        previous = actual
    return frames


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('fields', [schema.BATCH, schema.READ_ONLY + ('moving',),
                                    ('actual_length', 'length', 'actual_change', 'work', 'no_response'),
                                    ('predicted_position', 'node_force', 'tension', 'reaction')])
def test_frame_replay(trajectory, fields):
    for actual, expected in trajectory:
        cases.check(actual, expected, fields)


@pytest.mark.simulator
@pytest.mark.compiled
def test_history_and_supports(trajectory):
    first, tight, release, last = (actual for actual, _ in trajectory)
    equal(first['tension'][0], 0)
    assert np.any(tight['tension'][0] > 0)
    assert np.any(tight['reaction'][0, 0, -1] != 0)
    equal(tight['velocity'][0, 0, -1, 2], 0.125)
    equal(tight['velocity'][0, 0, 0], 0)
    assert np.any(release['internal_extension'][0] != tight['internal_extension'][0])
    equal(last['length'][0], release['length'][0] + last['actual_change'][0])
    assert np.any(last['length'][0] != release['actual_length'][0])
    if len(first['arc']) > 128:
        assert not np.array_equal(last['position'][0], last['position'][128])


@pytest.mark.simulator
@pytest.mark.compiled
def test_disabled_and_invalid(backend):
    sim = Sim(XML, 1, 'sim')
    before = len(backend)
    with pytest.raises(ValueError, match='environment count'):
        step_cable.enable(sim, cases.initial(7), cases.MATERIALS)
    sim.step()
    assert not _records() and not step_extension.read_state(sim)
    equal(sim.read('time')['time'], cases.DT)
    assert len(backend) == before
    with pytest.raises(NotImplementedError, match='sim'):
        step_cable.enable(Sim(XML), cases.initial(1), cases.MATERIALS)
