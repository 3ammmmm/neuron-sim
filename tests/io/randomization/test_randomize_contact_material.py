"""Independent scalar material mapping and identity-based reset checks, then the same material plans on NKI and
on lowered trn2 programs.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.io.randomization.env_random_stream.reference import env_random_stream
from neuron_sim.io.randomization.randomize_contact_material.reference import randomize_contact_material
from neuron_sim.io.randomization.randomize_contact_material.reference import randomize_contact_material as reference

FIELDS = ('geom_friction', 'geom_solref', 'geom_solimp')


def _reference_case(dtype, count):
    ids = np.arange(count, dtype=np.uint32) * 13 + 501
    _, unit, _ = env_random_stream(73, ids, ids % 7, 8, ids.astype(np.uint64), size=30, dtype=dtype)
    bounds = np.array([[-.5, .25], [0, .125], [-.25, .25], [-.125, .125], [-1, 1],
                       [-.5, .5], [-.25, .125], [-.125, .25], [-1, 1], [-2, 2]], dtype)
    return dict(geom_friction=np.array([[1, .005, .01], [.3, 0, .5], [.7, .01, .1]], dtype),
                geom_solref=np.array([[.02, 1], [-20, -4], [0, -2]], dtype),
                geom_solimp=np.array([[.9, .95, .001, .5, 2], [.75, .2, 0, .1, 1], [.1, .4, .2, .6, 3]], dtype),
                group=np.array([2, 0, 2]), samples=unit.reshape(count, 3, 10),
                ranges=np.stack([bounds / 2, bounds, bounds]), env_ids=ids, selected=ids, min_timeconst=.008)


def _reference(case):
    expected = []
    for samples in case['samples']:
        materials = []
        for geom, slot in enumerate(case['group']):
            values = [float(value) for field in FIELDS for value in case[field][geom]]
            for component, sample in enumerate(samples[slot]):
                low, high = map(float, case['ranges'][slot, component])
                values[component] += low + float(sample) * (high - low)
            for component in range(3):
                values[component] = max(0, values[component])
            if min(values[3:5]) <= 0 < max(values[3:5]):
                values[3:5] = [.02, 1]
            if values[3] > 0:
                values[3] = max(case['min_timeconst'], values[3])
            for component in (5, 6, 8):
                values[component] = min(.9999, max(.0001, values[component]))
            values[7] = max(0, values[7])
            values[9] = max(1, values[9])
            materials.append(values)
        expected.append(materials)
    return np.array(expected)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('count', [1, 129])
def test_scalar_mapping(dtype, count):
    case = _reference_case(dtype, count)
    expected = _reference(case)
    for value in case.values():
        if isinstance(value, np.ndarray):
            value.flags.writeable = False
    result = randomize_contact_material(**case)
    assert set(result) == set(FIELDS)
    assert all(result[name].dtype == dtype for name in FIELDS)
    actual = np.concatenate([result[name] for name in FIELDS], axis=-1)
    assert actual.shape == expected.shape
    if dtype == np.float32:
        ratio = np.abs(actual - expected) / (16 * np.finfo(np.float32).eps * (1 + np.abs(expected)))
        assert ratio.max() <= 1
    else:
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_replay_permuted_ids_and_duplicates(dtype):
    case = _reference_case(dtype, 129)
    ids = case['env_ids']
    case['selected'] = ids[::3]
    original = randomize_contact_material(**case)
    order = np.random.default_rng(99).permutation(len(ids))
    case.update(env_ids=ids[order], samples=case['samples'][order], selected=np.repeat(ids[::3][::-1], 3))
    again = randomize_contact_material(**case)
    replay = randomize_contact_material(**case, current=again)
    for field in FIELDS:
        np.testing.assert_array_equal(original[field][order], again[field])
        np.testing.assert_array_equal(again[field], replay[field])
        np.testing.assert_array_equal(original[field][1], case[field])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_restore_precedence_and_isolation(dtype):
    case = _reference_case(dtype, 7)
    ids = case['env_ids']
    current = {name: np.stack([case[name] + row for row in range(1, 8)]) for name in FIELDS}
    for value in current.values():
        value.flags.writeable = False
    case['samples'][1:] = np.nan
    case['samples'][0] = 0
    case['samples'][0, 1] = np.inf
    case.update(selected=ids[[2, 0, 0]], restore=ids[[2, 3, 3]])
    result = randomize_contact_material(**case, current=current)
    for field in FIELDS:
        output = result[field]
        for row in (2, 3):
            assert output[row].tobytes() == case[field].tobytes()
        for row in (1, 4, 5, 6):
            assert output[row].tobytes() == current[field][row].tobytes()
        assert not np.shares_memory(output, current[field])
        assert not np.shares_memory(output, case[field])
        output[2, 0] = 99
        np.testing.assert_array_equal(output[3], case[field])
    np.testing.assert_array_equal(result['geom_friction'][0, 0], np.array([.5, .005, 0], dtype))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_endpoints_and_legalization(dtype):
    case = _reference_case(dtype, 2)
    case['samples'][0] = 0
    case['samples'][1] = 1
    case['ranges'][:] = 0
    case['ranges'][2, :3] = [[-2, 1], [.125, .125], [-1, .5]]
    case['geom_solref'][:] = [[.001, .5], [0, -2], [-3, 1]]
    case['geom_solimp'][:] = [2, -1, -2, 0, .5]
    result = randomize_contact_material(**case)
    expected = np.array([[0, .005, 0], [2, .005, .51]], dtype)
    expected[:, 1] += dtype(.125)
    np.testing.assert_array_equal(result['geom_friction'][:, 0], expected)
    for row in range(2):
        np.testing.assert_array_equal(result['geom_solref'][row], np.array([[.008, .5], [0, -2], [.02, 1]], dtype))
        np.testing.assert_array_equal(result['geom_solimp'][row], np.array([[.9999, .0001, 0, .0001, 1]] * 3, dtype))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_empty_selection_and_fixed_ranges(dtype):
    case = _reference_case(dtype, 1)
    case['ranges'][:] = dtype(.1)
    result = randomize_contact_material(**case)
    np.testing.assert_array_equal(result['geom_friction'][0], case['geom_friction'] + dtype(.1))
    case.update(selected=[], samples=np.full_like(case['samples'], np.nan))
    retained = randomize_contact_material(**case, current=result)
    for name in FIELDS:
        assert retained[name].tobytes() == result[name].tobytes()


@pytest.mark.parametrize('changes', [dict(selected=[-1]), dict(restore=[23]), dict(selected=[501.]),
                                     dict(env_ids=[501, 501]), dict(group=[0, 3, 0]), dict(group=[0, -1, 1]),
                                     dict(min_timeconst=-1), dict(samples=np.zeros((2, 3, 9))),
                                     dict(ranges=np.zeros((3, 10, 2), np.float32))])
def test_invalid_layout_or_ids(changes):
    with pytest.raises(ValueError):
        randomize_contact_material(**(_reference_case(np.float64, 2) | changes))


@pytest.mark.parametrize('field, value', [('samples', np.nan), ('samples', 1.1), ('samples', -.1),
                                          ('ranges', np.inf), ('ranges', 2), ('geom_solref', np.nan)])
def test_invalid_values(field, value):
    case = _reference_case(np.float32, 1)
    case[field].flat[0] = value
    with pytest.raises(ValueError):
        randomize_contact_material(**case)


def _kernel_case(count, seed):
    rng = np.random.default_rng(seed)
    ids = np.arange(count, dtype=np.uint32) + 2**24
    special = [0, 0xffffffff, 0xfffffffe, 0x80000000, 0x80000001]
    ids[:min(count, 5)] = special[:count]
    rng.shuffle(ids)
    bounds = np.array([[-.5, .25], [.125, .125], [-.25, .25], [-.125, .125], [-1, 1],
                       [-.5, .5], [-.25, .125], [-.125, .25], [-1, 1], [-2, 2]], np.float32)
    samples = rng.random((count, 4, 10), dtype=np.float32)
    samples[:, 1] = np.nan
    samples[:, 2] = np.inf
    base = dict(geom_friction=np.array([[1, .005, .01], [.3, 0, .5], [.7, .01, .1]], np.float32),
                geom_solref=np.array([[.001, .5], [-3, -2], [-3, 1]], np.float32),
                geom_solimp=np.array([[2, -1, -2, 0, .5], [.75, .2, 0, .1, 1], [.1, .4, .2, .6, 3]], np.float32))
    current = {name: rng.standard_normal((count, *field.shape), dtype=np.float32) for name, field in base.items()}
    current['geom_solimp'][:, 1, :3] = [-0., np.nan, np.inf]
    return dict(**base, group=np.array([3, 0, 3]), samples=samples, env_ids=ids, selected=ids[::-1], restore=[],
                ranges=np.stack([bounds / 2, bounds, bounds, bounds]), current=current, min_timeconst=.008)


@pytest.fixture(params=['level1', pytest.param('level2', marks=pytest.mark.compiled)])
def launch(request, tmp_path, monkeypatch):
    if request.param == 'level1':
        return lambda kernel, args: kernel.simulate_batch(*args)

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    from tests.support.compiled import compile_trn2

    def compiled(kernel, args):
        folder = tmp_path / str(len(list(tmp_path.iterdir())))
        folder.mkdir()
        neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        size = Path(neff).stat().st_size
        assert size > 0
        (folder / 'sg00/instruction_stats.txt').read_text()
        return outputs

    return compiled


def _run(kernel, case, launch):
    from neuron_sim.io.randomization.randomize_contact_material import kernel as device

    inputs = case.copy()
    inputs.pop('group')
    capacity = kernel.shapes[kernel.reads.index('requests')][-1]
    frame = device.prepare(**inputs, capacity=capacity)
    batches = []
    for index, args in enumerate(kernel.batches(frame)):
        real = min(128, frame.nenv - 128 * index)
        fields = dict(zip(kernel.reads, args, strict=True))
        fields['samples'][real:] = np.nan
        np.copyto(fields['requests'], fields['env_ids'], where=fields['valid'] == 0)
        material, status = launch(kernel, args)
        assert material.shape == (128, 1, 3, 10) and material.dtype == np.float32
        assert status.shape == (128, 1, 3, 1) and status.dtype == np.int32
        batches.append((material[:real, 0], status[:real, 0, :, 0]))
    assert len(batches) == (frame.nenv + 127) // 128
    return tuple(np.concatenate(parts) for parts in zip(*batches, strict=True))


def _check(kernel, case, launch, exact=False):
    from neuron_sim.io.randomization.randomize_contact_material import kernel as device

    expected = reference(**case)
    actual, status = _run(kernel, case, launch)
    reset = np.isin(case['env_ids'], case['restore'])
    active = np.isin(case['env_ids'], case['selected']) & ~reset
    bits = np.stack([active, reset, np.zeros_like(active)], axis=1).astype(np.int32)
    np.testing.assert_array_equal(status, bits, strict=True)
    for name, values in zip(device.FIELDS, np.split(actual, (3, 5), axis=2), strict=True):
        target = expected[name]
        assert values[~active].tobytes() == target[~active].tobytes()
        if exact:
            assert values[active].tobytes() == target[active].tobytes()
        if active.any():
            truth = target[active].astype(np.float64)
            ratio = np.abs(values[active] - truth) / (16 * np.finfo(np.float32).eps * (1 + np.abs(truth)))
            assert ratio.max() <= 1
    return actual


@pytest.mark.simulator
@pytest.mark.parametrize('count,mode', [(1, 'restore'), (7, 'endpoints'), (7, 'ids'), (129, 'tail'),
                                        (129, 'empty'), (7, 'invalid')])
def test_commit(launch, count, mode):
    from neuron_sim.io.randomization.randomize_contact_material import kernel as device

    case = _kernel_case(count, 123 + count)
    ids = case['env_ids']
    if mode == 'tail':
        case['group'] = np.array([0, 3, 0])
    kernel = device.build((case['group'], 4, count + 2))
    assert 0 < kernel.sbuf_peak <= device.conv.CAPACITY
    first = _check(kernel, case, launch)
    case['samples'][:, (0, 3)] = .25
    if mode == 'endpoints':
        case['samples'][::2] = 0
        case['samples'][1::2] = 1
        case['ranges'][:, 3:5] = 0
        case['min_timeconst'] = .04
        case['current'] = None
    elif mode == 'ids':
        case.update(selected=[0xffffffff, 0xffffffff, 0x80000001, 0], restore=[0, 0, 0x80000000])
    elif mode == 'tail':
        case.update(selected=ids[[-1, 0, 0, 1]], restore=ids[[1, 2, 2]])
    elif mode == 'empty':
        case.update(selected=[], restore=[])
    elif mode == 'restore':
        case.update(selected=np.repeat(ids, 3), restore=np.repeat(ids, 3))
    else:
        case['samples'][:4, 3, 2] = [np.nan, np.inf, -.01, 1.01]
        actual, status = _run(kernel, case, launch)
        np.testing.assert_array_equal(status, [[0, 0, 1]] * 4 + [[1, 0, 0]] * 3)
        previous = np.concatenate([case['current'][name] for name in device.FIELDS], axis=2)
        assert actual[:4].tobytes() == previous[:4].tobytes()
        with pytest.raises(ValueError, match='active samples'):
            reference(**case)
        valid = reference(**(case | {'selected': ids[4:]}))
        for name, field in zip(device.FIELDS, np.split(actual, (3, 5), axis=2), strict=True):
            assert field[4:].tobytes() == valid[name][4:].tobytes()
        return
    inactive = ~np.isin(ids, case['selected']) | np.isin(ids, case['restore'])
    case['samples'][inactive] = np.nan
    second = _check(kernel, case, launch, exact=mode == 'endpoints')
    assert first.tobytes() != second.tobytes()


@pytest.mark.simulator
def test_level1_array_interface():
    from neuron_sim.io.randomization.randomize_contact_material import kernel as device

    case = _kernel_case(129, 75)
    case.update(selected=case['env_ids'][::2], restore=case['env_ids'][::5])
    expected = reference(**case)
    actual = device.randomize_contact_material(**case)
    for name in device.FIELDS:
        assert actual[name].tobytes() == expected[name].tobytes()
        assert not np.shares_memory(actual[name], case['current'][name])
    case['samples'][2, 0] = np.nan
    with pytest.raises(ValueError, match='active samples'):
        device.randomize_contact_material(**case)
