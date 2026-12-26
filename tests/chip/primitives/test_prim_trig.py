from pathlib import Path
from statistics import median
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.runtime import flags, launcher, loader
from tests.support import fixtures as testing
from tests.primitives import test_vector_math as math_cases
from tests.primitives import test_prim_recip as reciprocal
from tests.primitives import test_prim_rsqrt as roots
from tests.primitives import test_prim_trig as trig
from tests.support.chip_probe import MODELS, SIZES, inline, Probe, run_inline, empty_launch

pytestmark = pytest.mark.chip

REPORT = Path(__file__).resolve().parents[2] / 'docs/chip/prim.json'


def rearrange(context, source):
    from neuron_sim.runtime import conv as _conv

    indices = [4, 5, 1, 2, 2, 3]
    gathered = _conv.gather_static(context, source, indices)
    scattered = context.binary('fill', source, 0.)
    added = context.binary('fill', source, 0.)
    _conv.scatter_static(context, scattered, indices, source)
    _conv.scatter_add_static(context, added, indices, source)
    return gathered, scattered, added


def check_probe(name, inputs, outputs):
    source = inputs[0]
    if name == '_conv':
        indices = [4, 5, 1, 2, 2, 3]
        scattered = np.zeros_like(source)
        added = np.zeros_like(source)
        for index, body in enumerate(indices):
            scattered[:, :, body] = source[:, :, index]
            added[:, :, body] += source[:, :, index]
        for got, want in zip(outputs, (source[:, :, indices], scattered, added), strict=True):
            np.testing.assert_array_equal(got.view('I'), want.view('I'))
    elif name in ('prim_recip', 'prim_rsqrt'):
        reciprocal.check_values(outputs[0], 1 / (source if name == 'prim_recip' else np.sqrt(source)))
    elif name in ('prim_trig', 'atan2', 'acos', 'exp'):
        expected = trig_reference('sincos' if name == 'prim_trig' else name, source)
        for got, want in zip(outputs, expected.values(), strict=True):
            trig.compare(got, want, name == 'exp')


def workload(name):
    from neuron_sim.primitives import prim_recip, prim_rsqrt, prim_trig
    from neuron_sim.rigid.core.subtree_vel import kernel as subtree_vel
    from tests.support import kernel_contract_checks as _testing

    data = np.random.default_rng(101).uniform(.25, 1., (128, 1, 1, 1)).astype('f')
    if name.startswith('subtree_vel'):
        model, state = _testing.fixture('subtree_vel', name.split('/')[1], 128, 0)
        kernel = subtree_vel.build(model)
        return kernel, next(kernel.batches(state)), None
    if name.startswith('_math'):
        model_name = name.split('/')[1]
        model, bodies, geo, want = math_cases.geometry(model_name, 1, 128)
        fields = math_cases.values((128, 1, 1))
        local = np.concatenate(list(fields.values()), axis=-1)
        context, function = math_cases.combined(model, bodies, 1, geo.shape[2:])
        checks = model_name, fields, want, (128, 1, len(bodies), model.nv, 3)
        return inline(name, context, function, local, geo), (local, geo), checks
    modules = {'prim_recip': prim_recip, 'prim_rsqrt': prim_rsqrt, 'prim_trig': prim_trig}
    if name in modules:
        return modules[name].build(), (data,), None
    emit, rows, width = {'_conv': (rearrange, 6, 2), 'atan2': (trig.atan_pair, 1, 2),
                         'acos': (prim_trig.emit_acos, 1, 1), 'exp': (prim_trig.emit_exp, 1, 1)}[name]
    data = np.random.default_rng(101).uniform(-1., 1., (128, 1, rows, width)).astype('f')
    function, context = reciprocal.program(emit, data.shape)
    return inline(name, context, function, data), (data,), None


NAMES = ('prim_recip', 'prim_rsqrt', 'prim_trig', 'atan2', 'acos', 'exp', '_conv',
         *(f'{segment}/{model}' for segment in ('subtree_vel', '_math') for model in MODELS))


def benchmark(name, baseline=None):
    import nki

    kernel, inputs, checks = workload(name)
    probe = Probe(kernel)
    report = dict(probe.stats, runs={})
    if checks:
        model_name, fields, want, jac_shape = checks
        _, _, geometry, original = math_cases.geometry(model_name, 1)
        original_outputs = probe.run(inputs[0], geometry)
        math_cases.check_combined(original_outputs, model_name, fields, original, jac_shape)
    for size in SIZES:
        batches = size // 128
        arrays = tuple(np.concatenate([array] * batches) for array in inputs)
        outputs = probe.run(*arrays)
        assert all(np.isfinite(array).all() for array in outputs)
        for array in outputs:
            for batch in np.split(array, batches):
                np.testing.assert_array_equal(batch.view('I'), array[:128].view('I'))
        check_probe(name, arrays, outputs)
        if checks:
            for index, array in enumerate(outputs[-3:]):
                math_cases.check_support(model_name, index, array[:128], want[index])
        if name == '_conv' or name.startswith('subtree_vel'):
            for actual, expected in zip(outputs, nki.simulate(kernel.function)(*inputs), strict=True):
                np.testing.assert_array_equal(actual[:128].view('I'), expected.view('I'))
        if baseline is not None:
            times = [probe.launch() for _ in range(1000 // batches)]
            launch = median(value for step in times for value in step)
            report['runs'][str(size)] = dict(launches=1000, launches_per_step=batches, median_launch_us=launch,
                                            fixed_us=baseline, fixed_fraction=baseline / launch,
                                            us_per_env_step=median(map(sum, times)) / size)
    return report


def reference_errors():
    from neuron_sim.rigid.core.subtree_vel import kernel as subtree_vel
    from tests.support import kernel_contract_checks as _testing
    from tests.support.mujoco_reference import runner

    segment = runner.seglib.get('subtree_vel')
    result = {}
    for params in runner.plan_cases(segment, MODELS, nenv=128, seed=0, groups=1):
        case = runner.build_case(segment, params['model'], params['xml'], variant=params['variant'],
                                 nenv=params['nenv'], seed=params['seed'], group=params['group'])
        model = loader.put_model(case.mjm_e)
        data = loader.put_data(case.mjm_e, case.inputs, model, np.float32)
        expected = launcher.run_segment(model, data, segment.name, device='reference')
        kernel = subtree_vel.build(model)
        actual = _testing._outputs(model, data, kernel, 'trn')
        fields = {}
        for name, array in actual.items():
            reference = getattr(expected, name).astype('d')
            delta = abs(array - reference)
            assert np.isfinite(delta).all()
            relative = np.divide(delta, abs(reference), out=np.zeros_like(delta), where=reference != 0)
            fields[name] = dict(max_abs=float(delta.max()), max_rel=float(relative.max()),
                                zero_reference_mismatches=int(np.count_nonzero((reference == 0) & (delta != 0))),
                                worst_abs_env=int(np.unravel_index(delta.argmax(), delta.shape)[0]))
        result[case.model] = fields
    return result


def inverse_errors(kind):
    from neuron_sim.primitives import prim_recip, prim_rsqrt

    emit = prim_recip.emit_recip if kind == 'recip' else prim_rsqrt.emit_rsqrt
    data = reciprocal.samples()
    limits = np.finfo('f')
    data[50, 0, 0] = [np.nextafter(limits.tiny, np.float32(0)), np.nextafter(limits.tiny, np.float32(1))]

    def stages(context, source):
        raw = context.binary(kind + '_lut', source)
        return raw, *(emit(context, source, steps=steps) for steps in range(3))

    outputs = run_inline(stages, data)
    source = data.astype('d')
    with np.errstate(all='ignore'):
        reference = 1 / (source if kind == 'recip' else np.sqrt(source))
        rounded = reference.astype('f')
        default = outputs[2 if kind == 'recip' else 3]
        nan = np.isnan(rounded)
        np.testing.assert_array_equal(np.isnan(default), nan)
        reciprocal.check_values(default[~nan], rounded[~nan])
        expected = np.reciprocal(data) if kind == 'recip' else 1 / np.sqrt(data)
        max_ulp = reciprocal.check_values(default[~nan], expected[~nan])
    valid = np.isfinite(rounded) & (rounded != 0)
    magnitude = abs(source)
    buckets = {'subnormal': valid & (magnitude < limits.tiny),
               'tiny_to_1e-30': valid & (magnitude >= limits.tiny) & (magnitude < 1e-30)}
    for exponent in range(-30, 30, 5):
        buckets[str(exponent)] = valid & (magnitude >= 10.**exponent) & (magnitude < 10.**(exponent + 5))
    buckets['large'] = valid & (magnitude >= 1e30)
    report = {}
    for label, output in zip(('raw_lut', 'guarded', 'once', 'twice'), outputs, strict=True):
        errors = {}
        for bucket, mask in buckets.items():
            finite = mask & np.isfinite(output)
            relative = abs(output[finite] / reference[finite] - 1)
            errors[bucket] = dict(count=int(mask.sum()), nonfinite=int((mask & ~finite).sum()),
                                  median_rel=float(np.median(relative)) if relative.size else None,
                                  max_rel=float(relative.max()) if relative.size else None)
        report[label] = errors
    report['default_max_ulp_vs_numpy32'] = int(max_ulp)
    report['nan_sign_differences'] = int(np.count_nonzero(np.signbit(default[nan]) != np.signbit(expected[nan])))
    return report


TRIG = {'sincos': 'emit_sincos', 'atan2': 'atan_pair', 'acos': 'emit_acos', 'exp': 'emit_exp'}


def trig_reference(name, source):
    if name == 'sincos':
        return {'sin': np.sin(source), 'cos': np.cos(source)}
    if name == 'atan2':
        return {name: np.arctan2(source[..., :1], source[..., 1:])}
    if name == 'acos':
        return {name: np.arccos(np.clip(source, -1, 1))}
    return {name: np.exp(source)}


def trig_errors(name):
    from neuron_sim.primitives import prim_trig

    emit = trig.atan_pair if TRIG[name] == 'atan_pair' else getattr(prim_trig, TRIG[name])
    data = trig.samples(emit)
    actual = run_inline(emit, data)
    with np.errstate(all='ignore'):
        expected = trig_reference(name, data.astype('d'))
        numpy32 = trig_reference(name, data)
        report = {}
        for (key, reference), output in zip(expected.items(), actual, strict=True):
            rounded = reference.astype('f')
            trig.compare(output, rounded, name == 'exp')
            trig.compare(output, numpy32[key], name == 'exp')
            finite = np.isfinite(rounded)
            error = abs(output[finite] - reference[finite])
            report[key] = dict(max_abs=float(error.max()), finite=int(finite.sum()))
            report[key]['max_abs_vs_numpy32'] = float(abs(output[finite] - numpy32[key][finite]).max())
            if name == 'exp':
                report[key]['max_ulp'] = int(abs(output[finite].view('i') - rounded[finite].view('i')).max())
                distance = output[finite].view('i') - numpy32[key][finite].view('i')
                report[key]['max_ulp_vs_numpy32'] = int(abs(distance).max())
        return report


@pytest.mark.parametrize('module,case,args', [
    (reciprocal, 'test_guarded', (False, None)), (reciprocal, 'test_div', (None,)),
    (roots, 'test_normalize', (False, None)), (roots, 'test_rsqrt_second_step', ()),
    *[(roots, 'test_independence', (size,)) for size in (1, 7, 129)],
])
def test_inline_contract(module, case, args):
    with patch.object(module, 'run', run_inline):
        getattr(module, case)(*args)


@pytest.mark.parametrize('emit', ['emit_recip', 'emit_rsqrt'])
@pytest.mark.parametrize('direction', [-1, 1])
def test_newton(emit, direction):
    from neuron_sim.primitives import prim_recip, prim_rsqrt

    emit = prim_recip.emit_recip if emit == 'emit_recip' else prim_rsqrt.emit_rsqrt

    def seed(context, source):
        return context.binary('fill', source, 1. + direction * 400 * (2.**-23 if direction > 0 else 2.**-24))

    def pair(context, source):
        return tuple(emit(context, source, seed=seed, steps=steps) for steps in (0, 1))

    data = np.ones((128, 1, 2, 3), 'f')
    raw, refined = run_inline(pair, data)
    np.testing.assert_array_equal(raw.view('i') - data.view('i'), direction * 400)
    reciprocal.check_values(refined, data, 1)


@pytest.mark.parametrize('model_name', MODELS)
def test_combined_g4(model_name):
    model, bodies, geometry, want = math_cases.geometry(model_name, 4)
    fields = math_cases.values((128, 4, 1))
    local = np.concatenate(list(fields.values()), axis=-1)
    context, function = math_cases.combined(model, bodies, 4, geometry.shape[2:])
    probe = Probe(inline('_math', context, function, local, geometry))
    actual = probe.run(local, geometry)
    math_cases.check_combined(actual, model_name, fields, want, (128, 4, len(bodies), model.nv, 3))


@pytest.mark.parametrize('name', math_cases.ALGEBRA)
def test_algebra(name):
    fields = math_cases.values((128, 2, 3))
    keys = math_cases.ALGEBRA[name][0].split()
    data = np.concatenate([fields[key] for key in keys], axis=-1)

    def emit(context, source):
        return math_cases.algebra(context, name, math_cases.unpack(source, keys))

    actual, = run_inline(emit, data)
    math_cases.close(actual, math_cases.expected(name, fields))


def test_factor_solve():
    fields = math_cases.values((128, 2, 2))
    data = np.concatenate([fields['spd'], fields['rhs']], axis=-1)
    math_cases.check_spd(*run_inline(math_cases.factor_solve, data), fields)


def test_solve_given_factor():
    from neuron_sim.primitives.vector_math import kernel as _math

    fields = math_cases.values((128, 1, 2))
    matrix = fields['spd'].reshape(128, 1, 2, 6, 6).astype('d')
    lower = np.linalg.cholesky(matrix)
    inverse = 1 / np.diagonal(lower, axis1=-2, axis2=-1)
    data = np.concatenate((lower.reshape(fields['spd'].shape), inverse, fields['rhs']), axis=-1).astype('f')

    def solve(context, source):
        return _math.emit_solve6(context, source.cols(0, 36), source.cols(36, 6), source.cols(42, 6))

    actual, = run_inline(solve, data)
    math_cases.close(actual, np.linalg.solve(matrix, fields['rhs'][..., None])[..., 0])


@pytest.mark.parametrize('size', (1, 7, 129))
def test_combined_padding(size):
    group = (size + 127) // 128
    model, bodies, geometry, want = math_cases.geometry('pendula', group, size)
    fields = math_cases.values((128, group, 1))
    local = np.concatenate(list(fields.values()), axis=-1)
    context, function = math_cases.combined(model, bodies, group, geometry.shape[2:])
    probe = Probe(inline('_math', context, function, local, geometry))
    previous = None
    for fill in (0., 19.):
        for array in (local, geometry):
            array.reshape(128 * group, *array.shape[2:])[size:] = fill
        local.reshape(128 * group, -1)[size:, -42:-6:7] += 1.
        outputs = probe.run(local, geometry)
        valid = [array.reshape(128 * group, *array.shape[2:])[:size] for array in outputs]
        if previous is not None:
            for actual, original in zip(valid, previous, strict=True):
                np.testing.assert_array_equal(actual.view('I'), original.view('I'))
        for index, array in enumerate(outputs[-3:]):
            math_cases.check_support('pendula', index, array, want[index])
        previous = valid


@pytest.mark.parametrize('model_name', MODELS)
def test_level_scans(model_name):
    import nki

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.rigid.core.subtree_vel import kernel as subtree_vel

    model = loader.put_model(testing.model(model_name))
    data = np.arange(128 * model.nbody, dtype='f').reshape(128, 1, model.nbody, 1)

    def scans(context, source):
        down = context.binary('copy', source)
        up = context.binary('copy', source)
        for level in _conv.for_levels_down(model):
            if level[0] != 0:
                parents = _conv.gather_static(context, down, model.body_parentid[level])
                _conv.scatter_add_static(context, down, level, parents)
                context.release(parents)
        subtree_vel._sum_tree(context, model, up)
        return down, up

    down, up = data.copy(), data.copy()
    for body in range(1, model.nbody):
        down[:, :, body] += down[:, :, model.body_parentid[body]]
    for body in reversed(range(1, model.nbody)):
        up[:, :, model.body_parentid[body]] += up[:, :, body]
    function, context = reciprocal.program(scans, data.shape)
    actual = Probe(inline('scans', context, function, data)).run(data)
    for got, simulated, want in zip(actual, nki.simulate(function)(data), (down, up), strict=True):
        np.testing.assert_array_equal(got.view('I'), simulated.view('I'))
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize('chain', [trig.chain, math_cases.chain])
def test_chain_padding(chain):
    if chain is trig.chain:
        data = np.linspace(-1.7, 2.9, 256, dtype='f').reshape(256, 1, 1, 1)
        expected = np.sin(data), np.cos(data), data, abs(data), np.exp(np.sin(data)), data
    else:
        fields = math_cases.values((256, 1, 1))
        data = np.concatenate([fields[key] for key in ('quat', 'vec', 'step')], axis=-1)
        updated = math_cases.reference.quat_integrate(fields['quat'], fields['vec'], fields['step'][..., 0])
        expected = (math_cases.reference.quat_sub(updated, fields['quat']),)
    function, context = reciprocal.program(chain, data[:128].shape)
    probe = Probe(inline('chain', context, function, data[:128]))
    for size in (1, 7, 129):
        previous = None
        for fill in (0., np.nan if chain is trig.chain else 123.):
            padded = data.copy()
            padded[size:] = fill
            outputs = probe.run(padded)
            for index, (actual, want) in enumerate(zip(outputs, expected, strict=True)):
                if chain is trig.chain:
                    np.testing.assert_allclose(actual[:size], want[:size], atol=3e-5, rtol=2e-6)
                else:
                    math_cases.close(actual[:size], want[:size])
                if previous is not None:
                    np.testing.assert_array_equal(actual[:size].view('I'), previous[index][:size].view('I'))
            previous = outputs


@pytest.mark.parametrize('model', MODELS)
def test_subtree_contract(model):
    from tests.support import kernel_contract_checks as _testing

    for size, group in ((1, 1), (7, 2), (129, 1)):
        _testing.check_against_reference('subtree_vel', model, size, group, 340, device='trn')
    _testing.check_padding('subtree_vel', model, device='trn')


def test_flags():
    from tests.support import kernel_contract_checks as _testing

    model, data = _testing.fixture('check_state', 'pendula', 129, 0)
    prior = 1 << flags.bit('CONTACT_OVERFLOW')
    bad = 1 << flags.bit('BAD_STATE')
    data.flags[:] = bad | prior
    data.flags[::2] = prior
    data.qpos[[0, 128], 0] = [np.nan, np.inf]
    kernel = _testing._module('check_state').build(model)
    actual = _testing._outputs(model, data, kernel, 'trn')['flags']
    np.testing.assert_array_equal(actual, kernel.simulate(data).flags)
    assert actual[0] == actual[-1] == (prior | bad) and actual[2] == prior


def measure():
    baseline = empty_launch()
    kernels = {}
    for name in NAMES:
        kernels[name] = benchmark(name, baseline)
    errors = {kind: inverse_errors(kind) for kind in ('recip', 'rsqrt')}
    for name in TRIG:
        errors.update(trig_errors(name))
    return dict(target='trn2', G=1, kernels=kernels, float64_errors=errors,
                methodology=dict(timing='1000 blocking execute calls after warmup; one call per 128 rows',
                                 fixed='median of 1000 time <- time calls; independent baseline, ratio can exceed 1',
                                 instructions='per launch, post-coloring BIR by engine, not utilization cycles',
                                 sbuf='union of allocated SB byte intervals per partition excluding runtime reserves',
                                 buckets='abs(x) in [10^k,10^(k+5)); large >= 1e30; finite nonzero rounded references',
                                 relative='absolute error / abs(reference); zero reference mismatches counted '
                                          'separately'),
                subtree_vel=dict(nenv=128, seed=0, group=0, vs_reference=reference_errors()))
