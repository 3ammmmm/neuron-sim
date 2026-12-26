import json
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader, plan
from tests.support.chip_probe import ENGINES
from tests.rigid.integrators.test_implicit_muscle_entry import scene as muscle
from tests.runtime.test_resident_rk4_kernel import check_graph, frame

pytestmark = pytest.mark.chip

SCENES = ('Euler', 'implicitfast', 'RK4')
SIZES = (128, 1024)


def scene(name):
    if name == 'implicitfast':
        return muscle(np.float32)
    ground = '<geom type="plane" size="1 1 .1"/>' if name == 'RK4' else ''
    touch = '<contact geom1="ball" data="force"/>' if ground else ''
    source = mujoco.MjModel.from_xml_string(f'''<mujoco>
      <option integrator="{name}" timestep=".00390625" solver="CG" iterations="3">
        <flag island="disable"/>
      </option>
      <worldbody>{ground}<body pos="0 0 .098">
        <joint name="slide" type="slide" axis="0 0 1" damping=".25"/>
        <geom name="ball" size=".1" mass="1"/><site name="tip"/>
      </body></worldbody>
      <actuator><general name="drive" joint="slide" dyntype="filter" dynprm=".05"/></actuator>
      <sensor><clock/><jointpos joint="slide"/><jointvel joint="slide"/>
        <actuatorfrc actuator="drive"/><accelerometer site="tip"/><force site="tip"/>{touch}</sensor>
    </mujoco>''')
    return source, loader.put_model(source).cast(np.float32)


class Trace:
    def __init__(self):
        from neuron_sim.runtime import device as _device

        self.counts = {}
        self.loaded = {}
        self.calls = []
        self.compile_neff = _device._compile_neff
        self.compile = _device._compile
        self.runtime, self.session = _device._runtime()
        self.execute = type(self.session).execute

    def observe(self, kernel, folder):
        result = self.compile_neff(kernel, folder)
        path, = (Path(folder) / 'sg00').glob('bir_debug.*after-coloring_allocator_sb*.json')
        function, = json.loads(path.read_text())['functions']
        counts = Counter(ins['engine'] for block in function['blocks'] for ins in block['instructions'])
        labels = dict(ENGINES)
        labels.update({key: key for key in counts.keys() - ENGINES.keys()})
        self.counts[kernel.build_key] = {label: counts[key] for key, label in labels.items()}
        return result

    def load(self, kernel):
        result = self.compile(kernel)
        executable, reads, writes = result
        self.loaded[id(executable.model_ref)] = kernel, executable, reads, writes
        return result

    def run(self, model, view, names):
        from neuron_sim.runtime import conv as _conv, device as _device

        events, self.calls = [], []

        def traced(session, handle, inputs, outputs):
            kernel, executable, reads, writes = self.loaded[id(handle)]
            assert reads.keys() == inputs.keys() and writes.keys() == outputs.keys()
            self.calls.append((kernel, executable))
            return self.execute(session, handle, inputs, outputs)

        with patch.object(type(self.session), 'execute', traced), \
                patch.object(self.runtime.NrtpyTensor, 'numpy', side_effect=AssertionError('host read')), \
                patch.object(_device, '_upload_batch', side_effect=AssertionError('host upload')):
            for name in names:
                assert launcher.run_segment(model, view._data, name, device='trn') is view._data
                record = launcher.last_run()
                assert record['executed'] == 'chip' and not record['uploads']
                events.extend(record['launches'])
        instructions, launches = Counter(), Counter()
        read_bytes = write_bytes = peak = 0
        for (kernel, executable), event in zip(self.calls, events, strict=True):
            assert event['executed'] == 'chip' and event['kernel'] == kernel.segment
            assert 0 < kernel.sbuf_allocated <= _conv.CAPACITY
            peak = max(peak, kernel.sbuf_allocated)
            instructions.update(self.counts[kernel.build_key])
            launches[kernel.segment] += 1
            read_bytes += sum(info.size for info in executable.input_tensors_info.values())
            write_bytes += sum(info.size for info in executable.output_tensors_info.values())
        return dict(launches=len(events), kernels=dict(launches), instructions=dict(instructions),
                    input_bytes=read_bytes, output_bytes=write_bytes, sbuf_allocated=peak,
                    execute_us=sum(event['seconds'] for event in events) * 1e6)


def exercise(source, model, size, trace):
    from neuron_sim.runtime import device as _device
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.runtime.fused import integrate_finish_fused as fused

    SEGMENT = fused.BINDING.segment
    host, _ = frame(source, model, size, 13)
    separate, combined = (_testing.resident_view(model, host) for _ in range(2))
    steps = plan.build_plan(model).steps
    start = next(index for index, step in enumerate(steps) if step.name == 'check_state')
    while steps[start - 1].group == 'sensors' or steps[start - 1].name == 'rne_postconstraint':
        start -= 1
    names = tuple(step.name for step in steps[start:])
    assert fused.segments(model) == names
    node = fused.build_resident(model)
    entry = node.steps[0].target
    records = []
    for iteration in range(2):
        for view in (separate, combined):
            for step in steps[:start]:
                launcher.run_segment(model, view._data, step.name if step.kind == 'segment' else step, device='trn')
            if not iteration:
                _device.write(view._data, 'flags', [0], np.array([256], np.int32), view._recorder)
                _device.write(view._data, 'overflow_count', [0], np.full_like(host.overflow_count[:1], 7),
                              view._recorder)
            if names[-1] == 'integrate_euler' and not iteration:
                _device.write(view._data, 'qacc', [1], np.array([[2e10]], np.float32), view._recorder)
            for field in node.inputs:
                for batch in range(size // 128):
                    _device._input(view._data, field, batch)
            view._data.written.clear()
        before = combined.read('time', 'qpos', 'qvel', 'flags', 'overflow_count', 'act', 'act_dot')
        individual = trace.run(model, separate, names)
        together = trace.run(model, combined, (SEGMENT,))
        assert separate._data.written == combined._data.written == set(node.outputs)
        fields = set(node.outputs) | {'qacc', 'act_dot', 'overflow_count', 'solver_niter', 'sensordata',
                                      'cacc', 'cfrc_int', 'cfrc_ext', 'ctrl', 'qfrc_constraint'}
        expected, actual = (view.read(*fields) for view in (separate, combined))
        for field in fields:
            assert np.isfinite(actual[field]).all(), field
            assert actual[field].dtype == expected[field].dtype
            assert actual[field].tobytes() == expected[field].tobytes(), field
        np.testing.assert_array_equal(actual['time'], before['time'] + np.float32(model.opt.timestep))
        np.testing.assert_array_equal(actual['overflow_count'], before['overflow_count'])
        flags = before['flags'].copy()
        if names[-1] == 'integrate_euler':
            flags[1] |= 1
        np.testing.assert_array_equal(actual['flags'], flags)
        if model.nsensor:
            np.testing.assert_array_equal(actual['sensordata'][:, :4], np.column_stack(
                [before['time'], before['qpos'], before['qvel'], before['act']]))
        if names[-1] == 'integrate_implicit':
            assert {'actuator_length', 'actuator_velocity'} <= set(entry.reads)
        if names[-1] == 'integrate_rk4':
            program = next(program for program, _storage in combined._data.workspaces.values()
                           if program.steps[0].kernel is entry)
            check_graph(program, model)
            for stage in range(1, 4):
                assert any(step.path.startswith(f'stage{stage}_contact_assemble/') for step in program.steps)
        records.append(dict(separate=individual, fused=together))
    return dict(segments=names, fields=sorted(fields), writes=sorted(node.outputs),
                entry=dict(reads=entry.reads, writes=entry.writes, live_peak=entry.live_peak,
                           sbuf_allocated=entry.sbuf_allocated, instructions=dict(trace.counts[entry.build_key])),
                frames=records)


def measure(name):
    from neuron_sim.runtime import device as _device

    source, model = scene(name)
    trace = Trace()
    with patch.object(_device, '_compile_neff', trace.observe), patch.object(_device, '_compile', trace.load):
        return {str(size): exercise(source, model, size, trace) for size in SIZES}


@pytest.fixture(scope='module', params=SCENES)
def measured(request):
    return request.param, measure(request.param)


def test_fused_matches_segments(measured):
    name, sizes = measured
    assert set(sizes) == {str(size) for size in SIZES}
    for size, row in sizes.items():
        assert row['segments'][-2] == 'check_state', (name, size, row['segments'])
        assert row['segments'][-1].startswith('integrate_'), (name, size, row['segments'])
        assert len(row['frames']) == 2, (name, size)
        for record in row['frames']:
            assert record['fused']['launches'] > 0 and record['separate']['launches'] > 0, (name, size)
