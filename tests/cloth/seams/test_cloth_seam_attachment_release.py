"""Independent stitch and rigid binding edits on two moving cloth panels."""

import subprocess
from importlib.metadata import distribution
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.cloth.core.cloth_full_step.reference import cloth_full_step as membrane_reference
from neuron_sim.coupling.cloth_rigid.cloth_rigid_coupling.reference import cloth_rigid_coupling as coupling_reference
from neuron_sim.cloth.seams.cloth_seam_damage.reference import advance as seam_reference
from tests.support import compiled as compile_support
from tests.support.chip_probe import resources

REFERENCE = np.float32([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 0, 0], [2, 0, 0], [1, 1, 0]])
FACES = np.array([[0, 1, 2], [3, 4, 5]])
EDGES = np.array([[[1, 2], [3, 5]]])
DT = np.float32(.0625)
LIMIT = 16 * np.finfo(np.float32).eps
RELEASES = {'seam': (False, True), 'attachment': (True, False), 'both': (False, False), 'reconnect': (False, False)}
equal = np.testing.assert_array_equal


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def execute(request, tmp_path_factory):
    from nki import _config

    from neuron_sim.runtime.conv import CAPACITY, Kernel
    from tests.support.kernel_contract_checks import simulator_only

    if request.param == 'nki':
        def simulate(function, **inputs):
            with simulator_only():
                return function(**inputs)

        return simulate

    compile_trn2 = compile_support.namespace()['compile_trn2']
    root = distribution('neuronx-cc').locate_file('neuronxcc')
    programs = {}

    def launch(program, *ports):
        key = program.segment, program.shapes
        if key not in programs:
            folder = tmp_path_factory.mktemp(program.segment)
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
                neff, outputs = compile_trn2(program.function, *ports, artifacts_dir=str(folder),
                                             simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            log = (folder / 'log-neuron-cc.txt').read_text()
            assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
            report = resources(folder)
            assert 0 < report['sbuf_bytes_per_partition'] <= program.sbuf_peak <= CAPACITY
            work = folder / 'sg00'
            scheduled, = work.glob('bir_debug.*after-hbm_usage*.json')
            programs[key] = work, scheduled
            return outputs
        work, scheduled = programs[key]
        for name, port in zip(program.input_names or program.reads, ports, strict=True):
            np.save(work / f'{name}.npy', port)
        paths = [work / f'value_output_{index}-birsim.npy' for index in range(len(program.writes))]
        for path in paths:
            path.unlink()
        subprocess.run([root / 'starfish/bin/walrus_driver', '-i', scheduled, '--pass=bir_sim',
                        '--enable-birsim=true', '--mem-mode=physical', '--enable-check-outputs=false',
                        f'--program-dir={work.parent}', '--act-root-json', root / 'pwp/pwp_bin_trainium/act_info.json',
                        '--jobs=1'], cwd=work, check=True, capture_output=True, timeout=30)
        return tuple(np.load(path) for path in paths)

    def compiled(function, **inputs):
        with patch.object(Kernel, 'simulate_batch', autospec=True, side_effect=launch) as calls:
            result = function(**inputs)
        assert calls.call_count == (len(inputs['position']) + 127) // 128
        return result

    return compiled


def _initial(count):
    scale = np.linspace(.75, 1.25, count, dtype=np.float32)[:, None, None]
    velocity = scale * np.float32([[0, 0, 0], [.25, -.1, .2], [.1, .15, 0], [-.2, .1, -.1],
                                   [0, 0, 0], [0, -.2, .25]])
    fixed = np.zeros((count, 6), bool)
    fixed[:, [0, 4]] = True
    fixed[1::3, 1] = True
    velocity[fixed] = 0
    return dict(position=np.tile(REFERENCE, (count, 1, 1)), velocity=velocity, fixed=fixed, mass=1.,
                xpos=np.tile(np.float32([.5, .375, .125]), (count, 1, 1)),
                xquat=np.tile(np.float32([.5, .5, .5, .5]), (count, 1, 1)),
                body_velocity=scale * np.float32([.1, -.2, .05]), omega=scale * np.float32([.25, .1, -.125]),
                body_fixed=(np.arange(count) % 5 == 2)[:, None], damage=np.full((count, 1), .25, np.float32))


def _step(run, state, seam_on, attached, reset):
    from neuron_sim.cloth.core.cloth_full_step import kernel as cloth_full_step
    from neuron_sim.coupling.cloth_rigid.cloth_rigid_coupling import kernel as cloth_rigid_coupling
    from neuron_sim.cloth.seams.cloth_seam_damage import kernel as cloth_seam_damage

    nodes = {name: state[name] for name in ('position', 'velocity', 'mass', 'fixed')}
    membrane = run(cloth_full_step.cloth_full_step, **nodes, reference=REFERENCE, faces=FACES,
                   hinges=np.empty((0, 4), int), dt=DT, lame_lambda=[.5, .75], lame_mu=[.875, .625],
                   bending_stiffness=0., wind=np.zeros(3, np.float32), density=0., normal_coeff=0., tangent_coeff=0.)
    seam = run(cloth_seam_damage.advance, position=nodes['position'], velocity=nodes['velocity'], edges=EDGES,
               coordinate=[.25, .25], stiffness=1.25, damping=.375, rest_gap=[.25, 0., 0.], strength=2., rate=1.,
               dt=DT, damage=state['damage'], active=seam_on, reset=reset)
    body = {name: state[name] for name in ('xpos', 'xquat', 'body_velocity', 'omega', 'body_fixed')}
    coupled = run(cloth_rigid_coupling.cloth_rigid_coupling, **nodes, **body, body_mass=np.float32(2.),
                  inertia=np.eye(3, dtype=np.float32),
                  bindings=np.array([[0, 1, 2, 0]]), weights=[.125, .625, .25], local_offset=[.125, -.25, .25],
                  stiffness=1.5, damping=.5, dt=DT, active=attached,
                  external_force=membrane.total_force + seam.node_force)
    state.update(position=coupled.cloth.position, velocity=coupled.cloth.velocity, damage=seam.damage,
                 xpos=coupled.rigid.xpos, xquat=coupled.rigid.xquat, body_velocity=coupled.rigid.velocity,
                 omega=coupled.rigid.omega)
    return membrane, seam, coupled


def _reference(function, **inputs):
    from neuron_sim.cloth.core.cloth_full_step import kernel as cloth_full_step
    from neuron_sim.coupling.cloth_rigid.cloth_rigid_coupling import kernel as cloth_rigid_coupling
    from neuron_sim.cloth.seams.cloth_seam_damage import kernel as cloth_seam_damage

    references = {cloth_full_step.cloth_full_step: membrane_reference, cloth_seam_damage.advance: seam_reference,
                  cloth_rigid_coupling.cloth_rigid_coupling: coupling_reference}
    return references[function](**inputs)


def _check(actual, expected, frame, state, seam_on, attached):
    membrane, seam, coupled = actual
    panel, stitch, joint = expected
    fixed, locked = state['fixed'], state['body_fixed']
    terms = panel.total_force, stitch.node_force, joint.attachment.node_force
    scale = sum(abs(term.astype(float)) for term in terms)
    total = sum(terms)
    equal(joint.cloth.total_force, total)
    equal(joint.cloth.reaction, np.where(fixed[..., None], -total, 0.))
    errors = {}

    def compare(name, got, want):
        assert got.shape == want.shape and got.dtype == want.dtype, name
        if want.dtype == np.bool_:
            equal(got, want)
            return
        assert got.dtype == np.float32 and np.isfinite(got).all() and np.isfinite(want).all(), name
        magnitude = scale if name in ('cloth.total_force', 'cloth.reaction') else abs(want.astype(float))
        ratio = abs(got.astype(float) - want) / (LIMIT * (1 + magnitude))
        index = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio[index] <= 1., (name, frame, index, got[index], want[index], ratio[index])
        errors[name] = ratio[index], int(index[0])

    for group, values, targets in [('membrane', membrane, panel), ('seam', seam, stitch),
                                   ('attachment', coupled.attachment, joint.attachment),
                                   ('cloth', coupled.cloth, joint.cloth), ('rigid', coupled.rigid, joint.rigid)]:
        for field, got, want in zip(targets._fields, values, targets, strict=True):
            compare(f'{group}.{field}', got, want)
    compare('target_position', coupled.target_position, joint.target_position)
    compare('target_velocity', coupled.target_velocity, joint.target_velocity)
    near = np.count_nonzero(abs(stitch.damage - 1.) < 2 * LIMIT)
    assert near == 0
    if frame == 0:
        equal(membrane.total_force, 0.)
    else:
        assert np.all(np.any(membrane.total_force[:, [1, 3]] != 0, axis=-1))
    for mask, force in ((seam_on, seam.node_force), (attached, coupled.attachment.node_force)):
        equal(force[~mask[:, 0]], 0.)
        assert np.all(np.any(force[mask[:, 0], 1] != 0, axis=-1))
    equal(seam.point_force[~seam_on], 0.)
    equal(seam.trial_force[~seam_on], 0.)
    equal(seam.point_force[:, :, 0], -seam.point_force[:, :, 1])
    equal(coupled.attachment.point_force[~attached], 0.)
    equal(coupled.attachment.anchor_force[~attached], 0.)
    equal(coupled.attachment.anchor_torque[~attached], 0.)
    assert np.all(np.any(coupled.attachment.anchor_torque[attached] != 0, axis=-1))
    equal(coupled.attachment.anchor_force, -coupled.attachment.point_force)
    equal(coupled.cloth.reaction[fixed], -coupled.cloth.total_force[fixed])
    equal(coupled.cloth.reaction[~fixed], 0.)
    equal(coupled.cloth.position[fixed].view(np.uint32), joint.cloth.position[fixed].view(np.uint32))
    equal(coupled.cloth.velocity[fixed].view(np.uint32), 0)
    for got, want in zip(coupled.rigid[1:], joint.rigid[1:], strict=True):
        equal(got[locked].view(np.uint32), want[locked].view(np.uint32))


@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('sequence', RELEASES)
def test_panel_release(execute, sequence, count):
    device, reference = _initial(count), _initial(count)
    lanes = np.arange(count)
    offset = list(RELEASES).index(sequence)
    cases = np.array(list(RELEASES))[(lanes + lanes // 128 + offset) % len(RELEASES)]
    edits = np.array([RELEASES[case] for case in cases])
    connected = np.ones((count, 2), bool)
    reconnect = (cases == 'reconnect')[:, None]
    previous = connected
    for frame, current in enumerate((connected, connected, edits, edits | reconnect)):
        seam_on, attached = np.hsplit(current, 2)
        reset = seam_on & ~previous[:, :1]
        expected = _step(_reference, reference, seam_on, attached, reset)
        actual = _step(execute, device, seam_on, attached, reset)
        _check(actual, expected, frame, device, seam_on, attached)
        previous = current
