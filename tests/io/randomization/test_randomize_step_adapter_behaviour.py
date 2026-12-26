"""Bit-level transport and original randomization entry points."""

import numpy as np
import pytest

from neuron_sim.runtime import loader, plan
from neuron_sim.runtime.step_extension import StepExtension, bind_batch, with_extensions
from neuron_sim.io.randomization.randomize_step.static import BINDING as ORIGINAL
from neuron_sim.io.randomization.randomize_step.static import STATE
from neuron_sim.io.randomization.randomize_step_adapter.static import BINDING, RandomizeConfig
from neuron_sim.io.randomization.randomize_step import reference as numpy_ref
from tests.io.randomization.test_randomize_step import _case, _word

MASK = 2**32 - 1
PERIOD = 2**64


def _inputs(dtype=np.float32, size=7, slots=2):
    case = _case(dtype, size)
    case.update(seed=MASK, channel=0x80000001)
    case['ranges']['material_offset'] = np.zeros((slots, 10, 2), dtype)
    case['env_ids'] = MASK - np.arange(size, dtype=np.uint32) * 101
    case['episodes'] = np.resize(np.array([0, MASK, 2**31], np.uint32), size)
    case['counts'] = np.resize(np.array([0x89ABCDEFFFFFFFFF, 0, PERIOD - 1, MASK, 2**63, 2**32, 1], np.uint64), size)
    return case


def _config(case):
    return RandomizeConfig(**{key: case[key] for key in ('material', 'inertia', 'ranges', 'seed', 'channel')})


def _sources(record):
    return {name: record[name].copy() for name in ('env_ids', 'episodes', 'counts')}


def _bits(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert actual.tobytes() == expected.tobytes()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('size,slots', [(0, 2), (1, 3), (7, 2), (129, 4)])
def test_extension_round_trip(dtype, size, slots):
    case = _inputs(dtype, size, slots)
    config = _config(case)
    assert config.width == 10 * slots + 14
    result = numpy_ref.randomize_step(**case)
    result['words'].flat[:4] = [0, 2**31, MASK, 1]
    result['shape_scale'].flat[:1] = -0.0
    fields = config.pack(result)
    assert tuple(fields) == BINDING.writes == tuple('randomize_' + name for name in ORIGINAL.writes)
    assert BINDING.reads == tuple('randomize_' + name for name in ORIGINAL.reads)
    for name in ('counts', 'history_start'):
        pairs = fields['randomize_' + name]
        assert pairs.shape == (size, 2) and pairs.dtype == np.int32
        assert [[int(word) & MASK for word in row] for row in pairs] == [
            [int(value) & MASK, int(value) >> 32] for value in result[name]]
    for name in ('seed', 'env_ids', 'episodes', 'channel', 'words'):
        encoded = fields['randomize_' + name]
        assert encoded.dtype == np.int32
        _bits(encoded.view(np.uint32), result[name])
    base = loader.put_model(loader.compile_source('<mujoco/>'))
    model = with_extensions(base, StepExtension(BINDING, 'advance', config.fields))
    assert not plan.declarations(base) and not hasattr(model, 'material')
    data = bind_batch(model, loader.make_data(base, size, dtype), **fields,
                      randomize_selected=case['selected'], randomize_apply=case['apply'])
    restored = config.unpack(data, **_sources(result))
    for name in ORIGINAL.writes:
        _bits(getattr(restored, name), result[name])
        assert not np.shares_memory(fields['randomize_' + name], result[name])
        assert not np.shares_memory(getattr(restored, name), getattr(data, 'randomize_' + name))
    for name in ('selected', 'apply'):
        _bits(getattr(restored, name), case[name])


@pytest.mark.simulator
@pytest.mark.parametrize('device,dtype', [('reference', np.float32), ('reference', np.float64),
                                          pytest.param('sim', np.float32, marks=pytest.mark.simulator)])
def test_reordered_continuation(device, dtype):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.io.randomization.randomize_step import kernel
    case = _inputs(dtype)
    case['counts'][4] = 0xFFFFFFFFFFFFFFFE
    case['counts'][1] = 0x80000000FFFFFFFF
    config = _config(case)
    first = numpy_ref.randomize_step(**case)
    order = [4, 2, 1, 6, 3, 0]
    selected = np.array([True, False, True, False, True, False])
    fields = {key: value[order] for key, value in config.pack(first).items()}
    fields.update(randomize_selected=selected, randomize_apply=selected & [True, False, False, False, True, False])
    sources = {key: value[order] for key, value in _sources(first).items()}
    batch = config.unpack(fields, **sources)
    if device == 'sim':
        with _testing.simulator_only():
            result = kernel.build(config).simulate(batch)
    else:
        result = numpy_ref.run(config, batch)
    address = dict(sources, seed=MASK, channel=0x80000001)
    for row in np.flatnonzero(selected):
        start = int(sources['counts'][row])
        assert int(result.history_start[row]) == start
        assert int(result.counts[row]) == (start + 34) % PERIOD
        assert result.words[row].tolist() == [_word(address, row, index) for index in range(34)]
    for name in STATE:
        _bits(getattr(result, name)[~selected], first[name][order][~selected])
    _bits(result.applied, fields['randomize_apply'])
    assert not result.bad.any()
    next_fields = dict(fields, **config.pack(result))
    resumed = config.unpack(next_fields, **dict(sources, counts=result.counts))
    for name in ORIGINAL.writes:
        _bits(getattr(resumed, name), getattr(result, name))


def test_single_body_layout():
    case = _inputs(slots=3)
    case['inertia'] = {name: value[1:] for name, value in case['inertia'].items()}
    for name in ('mass_scale', 'shape_scale', 'com_offset'):
        case['ranges'][name] = case['ranges'][name][1:]
    config = _config(case)
    record = numpy_ref.randomize_step(**case)
    fields = config.pack(record)
    assert config.width == 37 and fields['randomize_words'].shape == (7, 37)
    assert fields['randomize_reference_inertia'].shape == (7, 1, 3, 3)
    assert fields['randomize_counts'][0].tolist() == [36, -1985229328]


@pytest.mark.parametrize('name', ['counts', 'history_start', 'env_ids', 'episodes', 'seed', 'channel', 'words',
                                  'apply', 'progress', 'duplicate'])
def test_corrupt_extension(name):
    case = _inputs()
    config = _config(case)
    record = numpy_ref.randomize_step(**case)
    fields = config.pack(record)
    fields.update(randomize_selected=case['selected'], randomize_apply=case['apply'])
    sources = _sources(record)
    if name in ('counts', 'history_start'):
        fields['randomize_' + name] = fields['randomize_' + name][:, ::-1]
    elif name == 'words':
        fields['randomize_words'] = fields['randomize_words'][:, :2]
    elif name == 'progress':
        fields['randomize_counts'][0, 0] -= 32
        sources['counts'][0] -= np.uint64(32)
    elif name == 'duplicate':
        fields['randomize_env_ids'][1] = fields['randomize_env_ids'][0]
        sources['env_ids'][1] = sources['env_ids'][0]
    elif name == 'apply':
        fields['randomize_apply'][1] = True
    elif name in ('episodes', 'env_ids'):
        fields['randomize_' + name] = np.roll(fields['randomize_' + name], 1)
    else:
        fields['randomize_' + name][0] = 0
    with pytest.raises(ValueError):
        config.unpack(fields, **sources)


@pytest.mark.parametrize('name', ['counts', 'history_start', 'words', 'env_ids', 'episodes', 'seed', 'channel'])
def test_reject_lossy_input(name):
    case = _inputs()
    record = numpy_ref.randomize_step(**case)
    record[name] = record[name].astype(np.uint32 if record[name].dtype == np.uint64 else np.int32)
    with pytest.raises(ValueError, match=name):
        _config(case).pack(record)


def test_shared_config_isolated():
    case = _inputs()
    config = _config(case)
    case['material']['group'][0] = 99
    case['ranges']['shape_scale'].fill(0)
    case['inertia']['body_mass'].fill(0)
    assert config.material['group'][0] == 1 and config.inertia['body_mass'][1] == 2
    assert config.ranges['shape_scale'].min() == 1
    with pytest.raises(ValueError):
        config.material['group'][0] = 0
    with pytest.raises(ValueError, match='group'):
        _config(case)


@pytest.mark.parametrize('key,value', [('seed', -1), ('channel', 2**32), ('seed', 1.0), ('channel', True)])
def test_reject_invalid_key(key, value):
    case = _inputs()
    case[key] = value
    with pytest.raises(ValueError, match=key):
        _config(case)
