import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, layout, loader
from tests.support import fixtures as testing
from neuron_sim.types import DisableBit
from tests.chip.rigid.test_solve_m import run
from tests.support.chip_probe import SIZES, Probe, empty_launch, inline
from tests.rigid.core.test_passive_fluid import fluid as fluid
from tests.support import segment_chip_measure as chip_measure

pytestmark = pytest.mark.chip

MODELS = {'passive': ('pendula', 'humanoid', 'constraints', 'actuator'), 'passive_gravcomp': ('pendula',),
          'passive_fluid': ('pendula', 'humanoid'),
          'actuation': ('pendula', 'humanoid', 'arm', 'quadruped', 'actuator'),
          'acceleration': ('pendula', 'humanoid', 'arm')}


def benchmark(module, name, baseline=None):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.rigid.core.acceleration import kernel as acceleration
    from neuron_sim.actuation.core.actuation import kernel as actuation
    from neuron_sim.rigid.core.passive_fluid import kernel as passive_fluid
    segment = module.BINDING.segment
    mjm = testing.model(name)
    if module is passive_fluid:
        mjm.opt.density, mjm.opt.viscosity = 1.2, .07
        mjm.opt.wind[:] = [.4, -.3, .2]
    stages = ['mj_fwdPosition', 'mj_fwdVelocity' if module in (actuation, acceleration) else 'mj_comVel']
    if module is acceleration:
        stages.append('mj_fwdActuation')
    model = loader.put_model(mjm)
    probe = Probe(module.build(model))
    declared = module.sbuf_bytes(model, probe.kernel.G)
    assert 0 < probe.stats['sbuf_bytes_per_partition'] <= declared == probe.kernel.sbuf_peak <= _conv.CAPACITY
    probe.stats.update(runs={}, errors={})
    tolerances = chip_measure.metrics.Tolerances.load().for_model(name.split('/')[0])
    for size in SIZES:
        sources = testing.staged(mjm, testing.states(mjm, size, 0), *stages)
        data = loader.put_data(mjm, sources, model, np.float32)
        for field in probe.kernel.writes:
            getattr(data, field).fill(13)
        probe.view = _testing.resident_view(model, data)
        actual = run(probe, size, baseline)
        reference = launcher.run_segment(model, data, segment, device='reference')
        errors = probe.stats['errors'][str(size)] = {}
        for field, values in actual.items():
            key = 'passive' if module is passive_fluid else segment
            floor, tol = tolerances.lookup(key, field, 'chip')
            result = chip_measure.metrics.check_array(field, values, getattr(reference, field), floor, tol, 'float32')
            assert result.ok, result.line()
            if values.size:
                errors[field] = dict(max_rel=float(result.err), worst=list(map(int, result.worst)))
    return probe.stats


@pytest.mark.parametrize('name', ('pendula', 'humanoid'))
def test_fluid_contract(fluid, name):
    from tests.support import kernel_contract_checks as _testing
    for size, group in ((1, 1), (7, 2), (129, 1)):
        _testing.check_against_reference('passive_fluid', name, size, group, 340, device='trn')
    _testing.check_padding('passive_fluid', name, device='trn')
    for group in (1, 4):
        assert _testing.check_capacity('passive_fluid', name, group, device='trn') > 0


@pytest.mark.parametrize('density,viscosity,disabled', [(0, 1, False), (1, 0, False), (1, 1, True), (0, 0, False)])
def test_fluid_modes(fluid, density, viscosity, disabled):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.rigid.core.passive_fluid import kernel as passive_fluid
    mjm = testing.model('pendula')
    mjm.opt.density, mjm.opt.viscosity = density, viscosity
    mjm.opt.wind[:] = 0
    if disabled:
        mjm.opt.disableflags |= int(DisableBit.SPRING | DisableBit.DAMPER)
    sources = testing.staged(mjm, testing.states(mjm, 3, 70), 'mj_fwdPosition', 'mj_comVel', 'mj_passive')
    model = loader.put_model(mjm)
    data = loader.put_data(mjm, sources, model, np.float32)
    expected = data.qfrc_fluid.copy()
    assert bool(np.any(expected)) == (not disabled and bool(density or viscosity))
    data.qfrc_fluid.fill(13)
    actual = _testing._outputs(model, data, passive_fluid.build(model), device='trn')
    _testing.assert_kernel_fields('passive_fluid', 'pendula', actual, {'qfrc_fluid': expected})


@pytest.mark.parametrize('name', ('arm21', 'arm26', 'general_dyntype', 'tendon_force_clamp'))
def test_actuator_contract(name):
    from tests.support import kernel_contract_checks as _testing
    model = f'actuator/{name}.xml'
    _testing.check_against_reference('actuation', model, 129, 4, 23, device='trn')
    _testing.check_padding('actuation', model, device='trn')
    for group in (1, 4):
        assert _testing.check_capacity('actuation', model, group, device='trn') > 0


@pytest.mark.parametrize('name', ('pendula', 'humanoid'))
@pytest.mark.parametrize('active,group', ((True, 1), (True, 4), (False, 1)))
def test_fluid_against_mujoco(fluid, name, active, group):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.rigid.core.passive_fluid import kernel as passive_fluid
    mjm = testing.model(name)
    if not active:
        mjm.opt.density = mjm.opt.viscosity = 0
    sources = testing.staged(mjm, testing.states(mjm, 7, 19), 'mj_fwdPosition', 'mj_comVel', 'mj_passive')
    model = loader.put_model(mjm)
    data = loader.put_data(mjm, sources, model, np.float32)
    expected = np.asarray([source.qfrc_fluid for source in sources], dtype=np.float32)
    data.qfrc_fluid.fill(13)
    kernel = passive_fluid.build(model, group)
    actual = _testing._outputs(model, data, kernel, device='trn')
    _testing.assert_kernel_fields('passive_fluid', name, actual, {'qfrc_fluid': expected})
    if active:
        assert np.any(expected)
    else:
        assert kernel.input_names == ()
        np.testing.assert_array_equal(actual['qfrc_fluid'], 0)


@pytest.mark.parametrize('name', ('actuator/arm21.xml', 'actuator/arm26.xml'))
@pytest.mark.parametrize('group', (1, 4))
def test_muscles(name, group):
    from tests.support import kernel_contract_checks as _testing
    _testing.check_against_reference('actuation', name, 7, group, 23, device='trn')


def test_fused_muscle_outputs():
    import nki
    import nki.isa as nisa
    import nki.language as nl
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.actuation.core.actuation import kernel as actuation
    name = "actuator/arm26.xml"
    model, data = _testing.fixture("actuation", name, 7, 23)
    ctx = _conv.Context(4)
    reads, writes = actuation.BINDING.reads, actuation.BINDING.writes
    for field in dict.fromkeys(reads + writes):
        rows, *width = getattr(data, field).shape[1:]
        ctx.fields[field] = ctx.temp(rows, width[0] if width else 1)
    live = ctx.live
    actuation.emit(ctx, model)
    assert ctx.live == live and ctx.instructions["DMA"] == 0
    consumers = tuple(ctx.binary("neg", ctx.fields[field]).slot for field in writes)
    shapes, ops = tuple(ctx.shapes), tuple(ctx.ops)

    @nki.jit
    def fused(ctrl, act, length, velocity, moment, gravity, old):
        tiles = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        for slot, argument in enumerate((ctrl, act, length, velocity, moment, gravity, old)):
            nisa.dma_copy(dst=tiles[slot], src=argument)
        _conv.execute_ops(tiles, ops)
        outputs = []
        for slot in consumers:
            out = nl.ndarray(shapes[slot], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=tiles[slot])
            outputs.append(out)
        return tuple(outputs)

    padded, valid = layout.pad(data, 4)
    inputs = tuple(getattr(padded, key).reshape(shapes[slot]) for slot, key in enumerate(reads))
    ctx.instructions['DMA'] = len(reads) + len(writes)
    outputs = Probe(inline('fused_muscle', ctx, fused, *inputs)).run(*inputs)
    expected = launcher.run_segment(model, data, 'actuation', device='reference')
    got = {key: out.reshape(len(valid), -1)[valid] for key, out in zip(writes, outputs, strict=True)}
    _testing.assert_kernel_fields('actuation', name, got, {key: -getattr(expected, key) for key in writes})


@pytest.mark.parametrize("curve", ("length", "speed", "bias", "dynamics"))
def test_curve_knots(curve):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.actuation.core.actuation import kernel as actuation
    prm = "0 2 -1 8 .5 1.5 1 1.4 1.5"
    modes = {"length": f'gaintype="muscle" gainprm="{prm}"',
             "speed": f'gaintype="muscle" gainprm="{prm}"',
             "bias": f'gainprm="0" biastype="muscle" biasprm="{prm}"'}
    modes_xml = [modes.get(curve, f'dyntype="muscle" dynprm=".01 .04 {width}" actearly="true"')
                 for width in (0, .5)]
    muscle = '<general joint="joint" lengthrange="0 2" {}/>'
    actuators = muscle.format(modes_xml[0]) + '<motor joint="joint"/>' + muscle.format(modes_xml[1])
    mjm = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body><joint name="joint" type="slide"/>'
                                         '<geom size=".1"/></body></worldbody><actuator>' + actuators +
                                         '</actuator></mujoco>')
    knots = {"length": [.5, .75, 1, 1.25, 1.5], "speed": [-1, 0, .5], "bias": [1, 1.25],
             "dynamics": [0, .25, .5, .75, 1]}[curve]
    points = (np.array(knots)[:, None] + [-.01, 0, .01]).ravel()
    model = loader.put_model(mjm)
    data = loader.put_data(mjm, testing.states(mjm, len(points), 42), model, np.float32)
    data.ctrl[:] = 1
    data.actuator_length[:] = 1
    data.actuator_velocity[:] = 0
    if curve == "dynamics":
        data.ctrl[:] = points[:, None]
        data.act[:] = .5
    elif curve == "speed":
        data.actuator_velocity[:] = points[:, None]
    else:
        data.actuator_length[:] = points[:, None]
    actual = _testing._outputs(model, data, actuation.build(model), device='trn')
    expected = launcher.run_segment(model, data, 'actuation', device='reference')
    _testing.assert_kernel_fields('actuation', '*', actual, {key: getattr(expected, key) for key in actual})


def measure():
    from neuron_sim.rigid.core.acceleration import kernel as acceleration
    from neuron_sim.actuation.core.actuation import kernel as actuation
    from neuron_sim.rigid.core.passive import kernel as passive
    from neuron_sim.rigid.core.passive_fluid import kernel as passive_fluid
    from neuron_sim.rigid.core.passive_gravcomp import kernel as passive_gravcomp
    CASES = ((passive, 'pendula'), (passive_gravcomp, 'pendula'), (passive_fluid, 'pendula'),
             (actuation, 'humanoid'), (actuation, 'actuator/arm26.xml'), (acceleration, 'arm'))
    baseline = empty_launch()
    kernels, measurements = {}, {}
    for module, name in CASES:
        segment = module.BINDING.segment
        stats = benchmark(module, name, baseline)
        kernels.setdefault(segment, {})[name] = stats
    for segment, models in MODELS.items():
        result = chip_measure.measure(segment, models, 128, 0)
        assert all(row['status'] == 'measured' for row in result['cases'])
        measurements[segment] = result
    return dict(target='trn2', G=1, seed=0, baseline='time <- time, 128 float32, median of 1000 blocking launches',
                resources='per launch, post-allocation BIR, excluding reserved SBUF',
                kernels=kernels, measurements=measurements)
