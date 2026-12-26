"""Address-level replay and closed-form model checks for the randomization step, then replay of one physical
program against independent reference records.
"""

import subprocess
from contextlib import nullcontext
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.io.randomization.randomize_step import static as layout
from neuron_sim.io.randomization.randomize_step import reference as segment
from neuron_sim.io.randomization.randomize_step.reference import BINDING, randomize_step, run
from neuron_sim.io.randomization.randomize_step.static import INERTIA, MATERIAL, PARAMETERS
from neuron_sim.io.randomization.randomize_step.reference import randomize_step as reference
from tests.support import compiled
from tests.support.chip_probe import resources

WIDTH = 34
PERIOD = 2**64
equal = np.testing.assert_array_equal


def _case(dtype=np.float64, size=7):
    rows = np.arange(size, dtype=np.uint32)
    material = dict(group=np.array([1, 0, 1]),
                    geom_friction=np.array([[1, .5, .25], [2, .25, .5], [3, .5, .5]], dtype),
                    geom_solref=np.tile(np.array([.125, 1], dtype), (3, 1)),
                    geom_solimp=np.tile(np.array([.25, .5, .125, .5, 2], dtype), (3, 1)))
    inertia = dict(body_mass=np.array([0, 2], dtype), body_ipos=np.array([[0, 0, 0], [0, 1, 0]], dtype),
                   body_inertia=np.array([np.zeros((3, 3)), np.diag([5, 4, 3])], dtype),
                   reference=np.array([[0, 0, 0], [1, 0, 0]], dtype))
    ranges = dict(material_offset=np.tile(np.array([0, .25], dtype), (2, 10, 1)),
                  mass_scale=np.array([[0, 0], [1, 2]], dtype),
                  shape_scale=np.tile(np.array([1, 2], dtype), (2, 3, 1)),
                  com_offset=np.tile(np.array([0, .5], dtype), (2, 3, 1)))
    return dict(material=material, inertia=inertia, ranges=ranges, seed=793, channel=31,
                env_ids=rows * 1009 + 7001, episodes=rows % 5,
                counts=np.resize(np.array([PERIOD - 3, 2**32 - 1, 72], np.uint64), size),
                selected=rows % 3 != 1, apply=rows % 3 == 0)


def _word(case, row, index):
    mask = 2**32 - 1
    position = (int(case['counts'][row]) + index) % PERIOD
    low, high = position & mask, position >> 32
    identity, episode = int(case['env_ids'][row]), int(case['episodes'][row])
    seed, channel = case['seed'], case['channel']
    for _ in range(10):
        left = low * 0xD2511F53
        right = identity * 0xCD9E8D57
        low, high = (right >> 32) ^ high ^ seed, right & mask
        identity, episode = (left >> 32) ^ episode ^ channel, left & mask
        seed = (seed + 0x9E3779B9) & mask
        channel = (channel + 0xBB67AE85) & mask
    return low


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('size', [0, 1, 7, 129])
def test_address_and_model(dtype, size):
    case = _case(dtype, size)
    for value in (case, case['material'], case['inertia'], case['ranges']):
        for array in value.values():
            if isinstance(array, np.ndarray):
                array.flags.writeable = False
    result = randomize_step(**case)
    assert tuple(result) == BINDING.writes
    equal(result['applied'], case['apply'])
    equal(result['history_valid'], case['selected'])
    assert not result['bad'].any()
    maximum = 0

    def check(name, expected):
        nonlocal maximum
        actual = result[name][row]
        assert actual.dtype == dtype
        ratio = np.abs(actual.astype(float) - expected) / (16 * np.finfo(dtype).eps * (np.abs(expected) + 1))
        assert np.max(ratio) <= 1, name
        maximum = max(maximum, np.max(ratio))

    for row, selected in enumerate(case['selected']):
        count = int(case['counts'][row])
        assert result['counts'][row] == (count + WIDTH * int(selected)) % PERIOD
        assert result['history_start'][row] == (count if selected else 0)
        words = np.array([_word(case, row, index) for index in range(WIDTH)], np.uint32)
        equal(result['words'][row], words if selected else np.zeros_like(words), strict=True)
        unit = (words >> 8) / 2**24 if dtype == np.float32 else words / 2**32
        offsets = unit[:20].reshape(2, 10) / 4
        factor = 1 + unit[21]
        shape = 1 + unit[22:28].reshape(2, 3)
        shift = unit[28:].reshape(2, 3) / 2
        check('material_offset', offsets * selected)
        check('mass_scale', np.array([0, factor]) * selected)
        check('shape_scale', shape * selected)
        check('com_offset', shift * selected)
        active = case['apply'][row]
        delta = offsets[[1, 0, 1]] * active
        for field, columns in zip(layout.MATERIAL, np.split(delta, [3, 5], axis=1), strict=True):
            check(field, case['material'][field] + columns)
        mass = 2 * factor if active else 2
        center = np.array([0., 1., 0.]) + shift[1] * active
        moments = np.array([1., 2., 3.])
        if active:
            moments *= factor * shape[1]**2
        central = np.diag(np.roll(moments, 1) + np.roll(moments, 2))
        offset = center - [1, 0, 0]
        reference = central + mass * (np.eye(3) * (offset @ offset) - np.outer(offset, offset))
        check('body_mass', np.array([0, mass]))
        check('body_ipos', np.array([[0, 0, 0], center]))
        check('body_inertia', np.array([np.zeros((3, 3)), central]))
        check('reference_inertia', np.array([np.zeros((3, 3)), reference]))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_reordered_batches_and_continuation(dtype):
    case = _case(dtype)
    first = randomize_step(**case)
    case.update(counts=first['counts'], selected=np.arange(7) % 2 == 0, apply=None, current=first)
    second = randomize_step(**case)
    for rows in (np.array([6, 2, 1]), np.array([4, 3, 0, 5])):
        batch = {key: value[rows] if isinstance(value, np.ndarray) else value for key, value in case.items()}
        batch['current'] = {key: value[rows] for key, value in first.items()}
        actual = randomize_step(**batch)
        for key, value in second.items():
            equal(actual[key], value[rows], strict=True)
    for row in (0, 2, 4, 6):
        equal(second['words'][row], [_word(case, row, index) for index in range(WIDTH)])
    for key in layout.STATE:
        equal(second[key][1::2], first[key][1::2], strict=True)
        assert not np.shares_memory(second[key], first[key])
    equal(second['body_mass'][:, 1][::2], 2 * second['mass_scale'][::2, 1])


def test_draw_only_then_rejection_preserves_overrides():
    case = _case(size=1)
    first = randomize_step(**case)
    case.update(counts=first['counts'], current=first, apply=np.array([False]))
    drawn = randomize_step(**case)
    assert not drawn['applied'][0] and not drawn['bad'][0]
    case.update(counts=drawn['counts'], current=drawn, apply=None)
    case['ranges']['mass_scale'][1] = -1
    rejected = randomize_step(**case)
    assert rejected['bad'][0] and not rejected['applied'][0]
    assert rejected['mass_scale'][0, 1] == -1
    for step, state in enumerate((drawn, rejected), 1):
        equal(state['counts'], first['counts'] + WIDTH * step)
        for key in (*layout.MATERIAL, *layout.INERTIA):
            equal(state[key], first[key], strict=True)


@pytest.mark.parametrize('field', ['seed', 'channel', 'episodes', 'env_ids', 'counts'])
def test_wrong_source_or_repeated_draw(field):
    case = _case()
    current = randomize_step(**case)
    case['current'] = current
    if field != 'counts':
        case['counts'] = current['counts']
        case[field] = case[field] + 1
    with pytest.raises(ValueError, match=field):
        randomize_step(**case)


def test_rewound_state():
    case = _case()
    case['current'] = randomize_step(**case)
    case['current']['counts'] = case['counts']
    with pytest.raises(ValueError, match='last draw'):
        randomize_step(**case)


def test_one_block_for_draw_and_application(monkeypatch):
    stream = segment.env_random_stream
    requests = []

    def record(*args, **kwargs):
        requests.append(kwargs['size'])
        return stream(*args, **kwargs)

    monkeypatch.setattr(segment, 'env_random_stream', record)
    case = _case()
    result = randomize_step(**case)
    assert requests == [WIDTH]
    equal(result['counts'], case['counts'] + case['selected'].astype(np.uint64) * WIDTH)


@pytest.mark.parametrize('problem', ['duplicate', 'mask', 'subset', 'range', 'group', 'precision'])
def test_invalid_inputs(problem):
    case = _case()
    if problem == 'duplicate':
        case['env_ids'][1] = case['env_ids'][0]
    elif problem == 'mask':
        case['selected'] = case['selected'].astype(int)
    elif problem == 'subset':
        case['apply'][1] = True
    elif problem == 'range':
        case['ranges']['com_offset'][1, 0] = [1, 0]
    elif problem == 'group':
        case['material']['group'][0] = 2
    else:
        case['ranges']['shape_scale'] = case['ranges']['shape_scale'].astype(np.float32)
    with pytest.raises(ValueError):
        randomize_step(**case)


def test_binding_and_fixed_values():
    assert BINDING is layout.BINDING and layout.STAGES == ()
    case = _case(size=1)
    case['ranges']['material_offset'][:] = -2
    case['ranges']['mass_scale'][1] = 3
    case['ranges']['shape_scale'][:] = 2
    case['ranges']['com_offset'][:] = 0
    initial = randomize_step(**dict(case, selected=np.array([False]), apply=None))
    model = SimpleNamespace(**{name: case[name] for name in ('material', 'inertia', 'ranges', 'seed', 'channel')})
    data = SimpleNamespace(**initial, selected=case['selected'], apply=case['apply'], replace=dict)
    assert all(hasattr(data, name) for name in BINDING.reads)
    updated = run(model, data)
    assert tuple(updated) == BINDING.writes
    equal(updated['counts'], [WIDTH - 3])
    equal(updated['material_offset'], -2)
    equal(updated['geom_friction'][0, :, 0], [0, 0, 1])
    equal(updated['body_mass'], [[0, 6]])
    equal(updated['body_inertia'][0, 1], np.diag([60, 48, 36]))


def _compiled(program, folder):
    from nki import _config

    from neuron_sim.runtime import conv as _conv

    compiler = compiled.namespace()
    program.compile()
    work = folder / 'sg00'
    root = Path(find_spec('neuronxcc').origin).parent
    driver = root / 'starfish/bin/walrus_driver'
    tables = root / 'pwp/pwp_bin_trainium/act_info.json'
    paths = [work / f'value_output_{index}-birsim.npy' for index in range(len(program.output_names))]
    scheduled = None

    def launch(*inputs):
        nonlocal scheduled
        if scheduled is None:
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
                neff, values = compiler['compile_trn2'](program.function, *inputs, artifacts_dir=str(folder),
                                                        simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            log = (folder / 'log-neuron-cc.txt').read_text()
            assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
            scheduled, = work.glob('bir_debug.*after-hbm_usage*.json')
            report = resources(folder)
            assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
            return values
        for name, value in zip(program.input_names, inputs, strict=True):
            np.save(work / f'{name}.npy', value)
        for path in paths:
            path.unlink()
        subprocess.run([driver, '-i', scheduled, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}', f'--act-root-json={tables}'],
                       cwd=work, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        return tuple(np.load(path) for path in paths)

    return launch


@pytest.fixture(scope='module', params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def check(request, tmp_path_factory):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.io.randomization.randomize_step import kernel as device
    from tests.support import kernel_contract_checks as _testing

    model = SimpleNamespace(**_case(np.float32))
    program = device.build(model)
    assert device.BINDING is BINDING
    assert (program.reads, program.writes) == (BINDING.reads, BINDING.writes)
    assert 0 < program.sbuf_peak <= _conv.CAPACITY
    if request.param == 'trn2':
        program.simulate_batch = _compiled(program, tmp_path_factory.mktemp('randomize'))

    def compare(case, previous=None):
        inputs = dict(case)
        for name in ('material', 'inertia', 'ranges'):
            setattr(model, name, inputs.pop(name))
        expected = reference(**case, current=previous)
        with _testing.simulator_only() if request.param == 'nki' else nullcontext():
            actual = program.run(**inputs, current=previous)
        assert tuple(actual) == BINDING.writes
        worst = (0., '', 0)
        for name, target in expected.items():
            value = actual[name]
            assert value.dtype == target.dtype and value.shape == target.shape
            if target.dtype != np.float32:
                np.testing.assert_array_equal(value, target, err_msg=name)
                continue
            bound = 16 * np.finfo(np.float32).eps * (1 + abs(target.astype(float)))
            error = np.abs(value.astype(float) - target) / bound
            worst = max(worst, (error.max(), name, np.unravel_index(error.argmax(), error.shape)[0]))
            assert error.max() <= 1, worst
            if name in PARAMETERS:
                bounds = case['ranges'][name]
                fixed = bounds[..., 0] == bounds[..., 1]
                np.testing.assert_array_equal(value[:, fixed].view(np.uint32), target[:, fixed].view(np.uint32))
            if previous is not None:
                frozen = ~case['selected'] if name in PARAMETERS else ~expected['applied']
                np.testing.assert_array_equal(value[frozen].view(np.uint32), previous[name][frozen].view(np.uint32))
        return actual

    return compare


@pytest.mark.simulator
@pytest.mark.parametrize('size', [1, 7, 129])
def test_addresses(check, size):
    case = _case(np.float32, size)
    case['selected'][-1] = case['apply'][-1] = True
    case['env_ids'][-1] = 0xffffffff
    result = check(case)
    np.testing.assert_array_equal(result['words'][-1], [_word(case, -1, index) for index in range(WIDTH)])
    assert result['body_mass'][-1, 1] != case['inertia']['body_mass'][1]
    assert result['geom_friction'][-1, 0, 0] != case['material']['geom_friction'][0, 0]


@pytest.mark.simulator
@pytest.mark.parametrize('mode', ['repeat', 'reorder', 'empty', 'draw', 'reject'])
def test_feedback(check, mode):
    case = _case(np.float32, 129 if mode == 'reorder' else 7)
    first = check(case)
    order = np.arange(len(case['counts']))
    if mode == 'reorder':
        order = np.roll(order[::-1], 3)
    previous = {name: value[order] for name, value in first.items()}
    for name in ('env_ids', 'episodes', 'counts'):
        case[name] = previous[name]
    case['selected'] = order % 4 != 1
    if mode == 'empty':
        case['selected'][:] = False
    case['apply'] = case['selected'] & (mode != 'draw')
    if mode == 'reject':
        case['ranges']['mass_scale'][1] = -1
    second = check(case, previous)
    np.testing.assert_array_equal(second['counts'], first['counts'][order] + case['selected'].astype(np.uint64) * WIDTH)
    np.testing.assert_array_equal(second['bad'], case['apply'] & (mode == 'reject'))
    if mode in ('draw', 'reject', 'empty'):
        for name in (*MATERIAL, *INERTIA):
            np.testing.assert_array_equal(second[name], previous[name])


@pytest.mark.simulator
@pytest.mark.parametrize('mode', ['keys', 'fixed', 'clip', 'cross', 'mixed'])
def test_runtime_rules(check, mode):
    case = _case(np.float32, 17)
    case.pop('apply')
    ranges = case['ranges']
    if mode == 'keys':
        case.update(seed=0xffffffff, channel=0x80000000)
        case['episodes'] += 0x80000000
    elif mode == 'fixed':
        case['inertia']['fixed'] = np.array([False, True])
        ranges['shape_scale'][:] = -1
    elif mode == 'clip':
        case['material']['min_timeconst'] = .25
        ranges['material_offset'][:, [0, 3, 5, 7, 9], :] = -2
    elif mode == 'cross':
        ranges['com_offset'][:] = [-.75, .125]
        ranges['shape_scale'][1, 1] = .625
        case['inertia']['body_inertia'][1, 0, 1] = case['inertia']['body_inertia'][1, 1, 0] = .25
    else:
        ranges['mass_scale'][1] = [-1, 1]
    result = check(case)
    if mode == 'mixed':
        assert result['bad'].any() and result['applied'].any()


@pytest.mark.simulator
@pytest.mark.parametrize('size', [0, 257])
def test_nki_alternate_topology(size):
    from neuron_sim.io.randomization.randomize_step import kernel as device
    from tests.support import kernel_contract_checks as _testing

    case = _case(np.float32, size)
    for name, value in case['inertia'].items():
        case['inertia'][name] = value[[1, 0, 1]]
    for name in PARAMETERS[1:]:
        case['ranges'][name] = case['ranges'][name][[1, 0, 1]]
    case['material']['group'] = np.zeros(3, np.int32)
    case['ranges']['material_offset'] = case['ranges']['material_offset'][:1]
    with _testing.simulator_only() if size else nullcontext():
        actual = device.randomize_step(**case, G=2)
    for name, value in reference(**case).items():
        np.testing.assert_array_equal(actual[name], value, strict=True, err_msg=name)


@pytest.mark.simulator
def test_nki_binding_and_replay_guard():
    from neuron_sim.io.randomization.randomize_step import kernel as device
    from tests.support import kernel_contract_checks as _testing

    case = _case(np.float32)
    model = SimpleNamespace(**case)
    with _testing.simulator_only():
        program = device.build(model)
        first = device.randomize_step(**case)
        data = SimpleNamespace(**first, selected=case['selected'], apply=case['apply'], replace=dict)
        updated = program.simulate(data)
    case['counts'] = first['counts']
    for name, value in reference(**case, current=first).items():
        np.testing.assert_array_equal(updated[name], value, strict=True, err_msg=name)
    for name in ('env_ids', 'episodes', 'counts', 'seed', 'channel'):
        with pytest.raises(ValueError, match=name):
            device.randomize_step(**dict(case, **{name: case[name] + 1}), current=first)
    with pytest.raises(ValueError, match='last draw'):
        device.randomize_step(**case, current=dict(first, history_start=first['counts']))
