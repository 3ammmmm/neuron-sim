"""Public pre-step dispatch, word addressing and continued physical batches."""

from dataclasses import replace

import numpy as np
import pytest

from neuron_sim.runtime.step_extension import StepExtension, enable, read_state
from neuron_sim.sim import Sim
from neuron_sim.io.randomization.randomize_step.static import MATERIAL, PARAMETERS, STATE
from neuron_sim.io.randomization.randomize_step_adapter.static import BINDING
from neuron_sim.io.randomization.randomize_step.reference import randomize_step
from tests.io.randomization.test_randomize_step_adapter_behaviour import _bits, _config, _inputs
from tests.io.randomization.test_randomize_step import _compiled
from tests.io.randomization.test_randomize_step import _word

SLIDER = '''<mujoco><option><flag constraint="disable"/></option><worldbody>
<body><joint type="slide"/><geom size=".1" mass="2"/></body></worldbody></mujoco>'''
LEAVES = ('randomize_step', 'randomize_com_entry', 'randomize_material_entry')


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=(pytest.mark.simulator, pytest.mark.compiled))])
def level(request, tmp_path_factory):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    original = _conv.Kernel.simulate_batch
    compiled, calls = {}, []

    def launch(leaf, *args):
        if leaf.segment not in LEAVES:
            return original(leaf, *args)
        calls.append(leaf.segment)
        if request.param == 'nki':
            with _testing.simulator_only():
                return original(leaf, *args)
        if leaf.function not in compiled:
            physical = leaf
            if leaf.segment == 'randomize_com_entry':
                physical = replace(leaf, input_names=tuple(f'arg{index}' for index in range(len(args))))
            compiled[leaf.function] = _compiled(physical, tmp_path_factory.mktemp(leaf.segment))
        return compiled[leaf.function](*args)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_conv.Kernel, 'simulate_batch', launch)
        yield calls


def _expected(case, previous, selected, apply):
    result = {name: value.copy() for name, value in previous.items()}
    address = dict(previous, seed=case['seed'], channel=case['channel'])
    slots = len(case['ranges']['material_offset'])
    width = 10 * slots + 7 * len(case['inertia']['body_mass'])
    dtype = result['body_mass'].dtype
    result['applied'] = apply.copy()
    for row in np.flatnonzero(selected):
        words = np.array([_word(address, row, index) for index in range(width)], np.uint32)
        result['words'][row] = words
        result['history_start'][row] = previous['counts'][row]
        result['history_valid'][row] = True
        result['counts'][row] = (int(previous['counts'][row]) + width) % 2**64
        unit = (words >> 8) / 2**24 if dtype == np.float32 else words / 2**32
        start = 0
        for name in PARAMETERS:
            low, high = np.moveaxis(case['ranges'][name], -1, 0).astype(float)
            fraction = unit[start:start + low.size].reshape(low.shape)
            result[name][row] = low + fraction * (high - low)
            start += low.size
        if not apply[row]:
            continue
        scale = result['mass_scale'][row, 1]
        mass = result['body_mass'][row, 1] = 2 * scale
        center = case['inertia']['body_ipos'][1] + result['com_offset'][row, 1]
        result['body_ipos'][row, 1] = center
        moments = np.array([1., 2., 3.]) * scale * result['shape_scale'][row, 1].astype(float)**2
        central = np.diag(np.roll(moments, 1) + np.roll(moments, 2))
        result['body_inertia'][row, 1] = central
        delta = center.astype(float) - case['inertia']['reference'][1]
        result['reference_inertia'][row, 1] = central + mass * (np.eye(3) * (delta @ delta) - np.outer(delta, delta))
        offsets = result['material_offset'][row, case['material']['group']]
        for name, offset in zip(MATERIAL, np.split(offsets, [3, 5], axis=1), strict=True):
            result[name][row] = case['material'][name] + offset
    return result


def _check(sim, cfg, expected, previous, selected):
    fields = read_state(sim)
    result = cfg.unpack(fields, **{name: expected[name] for name in ('env_ids', 'episodes', 'counts')})
    worst = 0.
    for name, target in expected.items():
        value = getattr(result, name)
        if name in STATE:
            _bits(value[~selected], previous[name][~selected])
        if target.dtype.kind != 'f':
            _bits(value, target)
        else:
            bound = 16 * np.finfo(target.dtype).eps * (1 + np.abs(target.astype(float)))
            ratio = np.max(np.abs(value.astype(float) - target) / bound)
            assert ratio <= 1, (name, ratio)
            worst = max(worst, ratio)
    return {name: getattr(result, name) for name in expected}


@pytest.mark.parametrize('size', [1, 7, 129])
def test_continuation(level, size):
    case = _inputs(size=size, slots=3 if size == 129 else 2)
    cfg = _config(case)
    previous = {key: value[::-1].copy() for key, value in randomize_step(**case).items()}
    selected = np.arange(size) % 3 != 1
    apply = selected & (np.arange(size) % 2 == 0)
    for device in ('reference', 'sim'):
        sim = Sim(SLIDER, size, device)
        declaration = StepExtension(BINDING, 'pre_step', cfg.fields, static_config=(('randomize_config', cfg),))
        enable(sim, declaration, **cfg.pack(previous), randomize_selected=selected, randomize_apply=apply)
        level.clear()
        sim.forward()
        sim.step(0)
        assert not level
        for name, value in cfg.pack(previous).items():
            _bits(read_state(sim)[name], value)
        record = previous
        for frame in range(2):
            expected = _expected(case, record, selected, apply)
            sim.step()
            record = _check(sim, cfg, expected, record, selected)
            assert level == (['randomize_step'] * ((size + 127) // 128) * (frame + 1) if device == 'sim' else [])


def test_isolation(level):
    sims = []
    for seed in (123, 987):
        case = _inputs()
        case['seed'] = seed
        case['ranges']['mass_scale'][1, 1] = 1 + seed / 1024
        cfg = _config(case)
        record = randomize_step(**case)
        sim = Sim(SLIDER, 7, 'sim')
        enable(sim, StepExtension(BINDING, 'pre_step', cfg.fields, static_config=(('randomize_config', cfg),)),
               **cfg.pack(record), randomize_selected=case['selected'], randomize_apply=case['apply'])
        sims.append((sim, cfg, case, record))
    for sim, cfg, case, record in reversed(sims):
        sim.step()
        expected = _expected(case, record, case['selected'], case['apply'])
        _check(sim, cfg, expected, record, case['selected'])


@pytest.mark.parametrize('device', ['sim', 'reference'])
def test_stale_history(level, device):
    case = _inputs()
    cfg = _config(case)
    fields = cfg.pack(randomize_step(**case))
    fields['randomize_counts'][0, 1] ^= 1
    sim = Sim(SLIDER, 7, device)
    enable(sim, StepExtension(BINDING, 'pre_step', cfg.fields, static_config=(('randomize_config', cfg),)),
           **fields, randomize_selected=case['selected'], randomize_apply=case['apply'])
    with pytest.raises(ValueError, match='stream progress'):
        sim.step()
