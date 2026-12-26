"""Check isolated contact writers."""

import json
from collections import Counter
from contextlib import ExitStack
from copy import copy
from statistics import median
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.runtime import launcher, loader
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, make_contact_layout
from neuron_sim.contact.narrowphase.narrowphase_sdf.static import CAND
from neuron_sim.contact.core.contact_compact.reference import compact
from tests.support import chip_probe
from tests.support.chip_probe import ENGINES, SIZES, Probe
from tests.contact.narrowphase.test_legacy_cylinder_pair import _case as legacy_case
from tests.contact.narrowphase import test_native_cylinder_pair as cylinders
from tests.contact.narrowphase.test_seven_family_dispatch import _cases
from tests.contact.narrowphase.test_ellipsoid_ellipsoid_pair import _scenes
from tests.contact.narrowphase.test_ellipsoid_ellipsoid_contacts import _axial_candidates
from tests.contact.core.test_narrowphase_sdf_reference import CASES, _cap_points, _exercise
from tests.support import segment_chip_measure as chip_measure
from tests.contact.narrowphase.test_native_capsule_cylinder_pair import _scene as cylinder_pose
from tests.contact.narrowphase.test_native_capsule_cylinder import WITNESSES
from tests.support import segment_chip_measure as measure

pytestmark = pytest.mark.chip

SPECIAL = ('ellipsoid_ellipsoid', 'cylinder_cylinder')
FORMAL = tuple(name for name in CASES if name not in SPECIAL)


def scene(family, legacy=False, dtype=np.float32):
    mjm, states = _cases(family, legacy, dtype)
    mjm.geom_rbound[:] = mjm.geom_rbound.astype(dtype)
    for state in states:
        state.geom_xpos[:] = state.geom_xpos.astype(dtype)
        state.geom_xmat[:] = state.geom_xmat.astype(dtype)
        mujoco.mj_collision(mjm, state)
    assert states[0].ncon and not states[-1].ncon
    return mjm, states


def inputs(model, states, size, dtype):
    data = loader.make_data(model, size, dtype)
    indices = np.arange(size) % len(states)
    for name in ('geom_xpos', 'geom_xmat'):
        field = getattr(data, name)
        field[:] = np.stack([getattr(state, name) for state in states])[indices].reshape(field.shape)
    data.pair_hit.fill(True)
    return data


def compare_contacts(mjm, states, packed, segment):
    metrics = chip_measure.metrics
    spec = chip_measure.segments.get(segment)
    key = chip_measure.segments.tolerance_key(spec, mjm=mjm)
    expected = [chip_measure.mjref.contacts(mjm, state) for state in states]
    replay = None
    if packed.dtype == np.float32:
        replay = [metrics.replay32_source(mjm, state.geom_xpos, state.geom_xmat, contact)
                  for state, contact in zip(states, expected, strict=True)]
        if segment == 'narrowphase_cylinder_cylinder' and mjm.ngeom == 3:
            for index, contact in enumerate(expected):
                if len(contact['pos']) == 4:
                    points = packed.contact_pos[index, packed.contact_cand[index] >= 0]
                    tied = _cap_points(contact['pos'], points, mjm.geom_size[1, 0])
                    expected[index] = dict(contact, pos=tied)
        if segment == 'narrowphase_ellipsoid_ellipsoid' and mjm.ngeom == 2:
            for index, (state, contact) in enumerate(zip(states, expected, strict=True)):
                rotations = state.geom_xmat.reshape(2, 3, 3)
                if state.ncon and not state.geom_xpos[:, 1:].any() and np.all(rotations == np.eye(3)):
                    direct = dict(contact_dist=contact['dist'][0], contact_pos=contact['pos'][0],
                                  contact_frame=contact['frame'].reshape(3, 3))
                    choices = _axial_candidates(mjm.geom_size, state.geom_xpos, rotations, mjm.opt, direct)
                    choice = choices[tuple(np.sign(packed.contact_pos[index, 0, 1:]))]
                    expected[index] = dict(contact, pos=choice['contact_pos'][None],
                                           dist=np.array([choice['contact_dist']]),
                                           frame=choice['contact_frame'].reshape(1, 9))
    names = ('contact_dist', 'contact_pos', 'contact_frame', 'contact_geom', 'contact_includemargin')
    records = {name: getattr(packed, name) for name in names}
    match = metrics.match_contacts(mjm, expected, records, key, metrics.Tolerances.load(),
                                    np.dtype(packed.dtype).name, packed.dtype, family=spec.contact,
                                    pointwise=True, replay=replay)
    errors = [item.line() for item in match.results if not item.ok]
    assert not errors, errors


def check(model, data, mjm, examples, segment, result):
    from tests.support import kernel_contract_checks as _testing

    numpy_ref = launcher.run_segment(model, data, segment, device='reference')
    for name in _testing._module(segment).BINDING.writes:
        if getattr(numpy_ref, name).dtype.kind != 'f':
            np.testing.assert_array_equal(getattr(result, name), getattr(numpy_ref, name), err_msg=name)
    packed = result if 'ncon' in _testing._module(segment).BINDING.writes else compact(model.cast(data.dtype), result)
    states = [examples[index % len(examples)] for index in range(data.nenv)]
    compare_contacts(mjm, states, packed, segment)
    return packed.ncon


def resources(folder):
    path, = (folder / 'sg00').glob('bir_debug.*after-coloring_allocator_sb*.json')
    function, = json.loads(path.read_text())['functions']
    counts = Counter(item['engine'] for block in function['blocks'] for item in block['instructions'])
    engines = dict(ENGINES, ALL='ALL', Unassigned='Unassigned')
    assert not counts.keys() - engines.keys(), counts
    spans = []
    for allocation in function['allocations']:
        for location in allocation.get('memorylocations', ()):
            if location['type'] == 'SB' and not location.get('runtime_reserved'):
                assert location['allocated'] and location['dims'][0] == 128
                start = location['addr']
                spans.append((start, start + location['dims'][1]))
    used = end = 0
    for start, stop in sorted(spans):
        used += max(0, stop - max(start, end))
        end = max(end, stop)
    return dict(instructions={name: counts[key] for key, name in engines.items()},
                sbuf_bytes_per_partition=used, neff_bytes=(folder / 'kernel.neff').stat().st_size)


def compile_pair(family, legacy=False):
    from tests.support import kernel_contract_checks as _testing

    mjm, states = scene(family, legacy)
    model = loader.put_model(mjm)
    entry = _testing._module('narrowphase_' + family)
    kernel = entry.build(model, G=1)
    assert (kernel.segment, kernel.reads, kernel.writes) == (entry.BINDING.segment, entry.BINDING.reads,
                                                            entry.BINDING.writes)
    with patch.object(chip_probe, 'resources', resources):
        probe = Probe(kernel)
    return mjm, states, model, probe


def resident(pair, size):
    from neuron_sim.runtime import device as _device
    from tests.support import kernel_contract_checks as _testing

    mjm, states, model, probe = pair
    data = inputs(model, states, size, np.float32)
    segment = probe.kernel.segment
    model.cache((_device.__name__, segment, size, 1), lambda: probe.executable)

    def once():
        state = launcher.run_segment(model, data, segment, device='trn')
        assert isinstance(state, _device.DeviceData) and launcher.last_run()['execution'] == 'chip'
        probe.view = _testing.resident_view(model, state)
        return probe.view.read(*probe.kernel.writes)

    first, second = once(), once()
    for name, field in first.items():
        assert np.isfinite(field).all() and field.tobytes() == second[name].tobytes(), name
    group = next(item for item in make_contact_layout(model).families if 'narrowphase_' + item.name == segment)
    outside = np.ones(data.cand_dist.shape[1], bool)
    outside[group.slots] = False
    for name in CAND:
        np.testing.assert_array_equal(first[name][:, outside], getattr(data, name)[:, outside])
    return check(model, data, mjm, states, segment, data.replace(**first))


@pytest.fixture(scope='module')
def harness():
    with chip_measure.harness_path():
        yield


@pytest.fixture(scope='module', params=tuple(CASES))
def pair(request):
    return compile_pair(request.param)


@pytest.mark.usefixtures('harness')
@pytest.mark.parametrize('size', SIZES)
def test_resident(pair, size):
    counts = resident(pair, size)
    assert counts.min() == 0 and counts.max() > 0
    if pair[-1].kernel.segment == 'narrowphase_cylinder_cylinder':
        assert counts.max() >= 4


@pytest.mark.usefixtures('harness')
@pytest.mark.parametrize('family,legacy', [(SPECIAL[0], False), (SPECIAL[1], False), (SPECIAL[1], True)])
def test_reference(family, legacy):
    _exercise(family, np.float64, *scene(family, legacy, np.float64))
    mjm, states = scene(family, legacy)
    model = loader.put_model(mjm)
    data = inputs(model, states, len(states), np.float32)
    segment = 'narrowphase_' + family
    result = launcher.run_segment(model, data, segment, device='reference')
    compare_contacts(mjm, states, compact(model.cast(np.float32), result), segment)


@pytest.mark.usefixtures('harness')
def test_legacy_cylinder():
    resident(compile_pair('cylinder_cylinder', True), 3)


def pair_reference(mjm, states, family):
    model = loader.put_model(mjm)
    segment = 'narrowphase_' + family
    for dtype in (np.float64, np.float32):
        data = inputs(model, states, len(states), dtype)
        numpy_ref = launcher.run_segment(model, data, segment, device='reference')
        compare_contacts(mjm, states, compact(model.cast(dtype), numpy_ref), segment)
    return model, data, segment


def pair_replay(mjm, states, family):
    from tests.support import kernel_contract_checks as _testing

    model, data, segment = pair_reference(mjm, states, family)
    device = launcher.run_segment(model, data, segment, device='trn')
    assert launcher.last_run()['execution'] == 'chip'
    outputs = _testing.resident_view(model, device).read(*_testing._module(segment).BINDING.writes)
    check(model, data, mjm, states, segment, data.replace(**outputs))


@pytest.mark.usefixtures('harness')
@pytest.mark.parametrize('iterations,tolerance', [(35, 1e-6), (12, 1e-6), (35, 1e-3)])
def test_ellipsoid_pair(iterations, tolerance):
    groups = {}
    for _, state, _ in _scenes(iterations, tolerance):
        groups.setdefault(state.model.geom_size.tobytes(), []).append(state)
    for states in groups.values():
        pair_replay(states[0].model, states, 'ellipsoid_ellipsoid')


def cylinder_batch(mode):
    if mode == 'legacy':
        mjm, positions, rotations, _ = legacy_case('side', None, np.float32)
    else:
        multi = mode == 'native'
        mjm = mujoco.MjModel.from_xml_string(f'''<mujoco><option><flag multiccd="{'enable' if multi else 'disable'}"/>
            </option><worldbody><geom name="base" type="cylinder" size=".21 .31"/>
            <body><freejoint/><geom name="tip" type="cylinder" size=".187 .294"/></body></worldbody>
            <contact><pair geom1="base" geom2="tip"/></contact></mujoco>''')
        poses = (cylinders.CAP, cylinders.TILTED, cylinders.OBLIQUE, cylinders.SIDE, cylinders.SEPARATED,
                 cylinders.REVERSE, cylinders.WORLD)
        records = [cylinders._reference(np.float32, *pose[:2], multi, 0., cylinders.SIZES, *pose[2:])[0]
                   for pose in poses]
        positions = [np.stack(record[::3]) for record in records]
        rotations = [np.stack(record[1::3]) for record in records]
    mjm.geom_size[:] = mjm.geom_size.astype(np.float32)
    mjm.geom_rbound[:] = mjm.geom_rbound.astype(np.float32)
    mjm.opt.ccd_tolerance = np.float32(mjm.opt.ccd_tolerance)
    states = []
    for pos, mat in zip(positions, rotations, strict=True):
        state = mujoco.MjData(mjm)
        mujoco.mj_kinematics(mjm, state)
        state.geom_xpos[:] = pos
        state.geom_xmat[:] = mat.reshape(2, 9)
        mujoco.mj_collision(mjm, state)
        states.append(state)
    return mjm, states


@pytest.mark.usefixtures('harness')
@pytest.mark.parametrize('mode', ['native', 'single', 'legacy'])
def test_cylinder_pair(mode):
    pair_replay(*cylinder_batch(mode), 'cylinder_cylinder')


@pytest.mark.usefixtures('harness')
def test_missing_contact():
    mjm, states = scene('ellipsoid_ellipsoid')
    model = loader.put_model(mjm)
    data = inputs(model, states, 1, np.float32)
    with pytest.raises(AssertionError, match='contact_set'):
        compare_contacts(mjm, states[:1], compact(model.cast(np.float32), data), 'narrowphase_ellipsoid_ellipsoid')


def benchmark(pair, size, baseline):
    counts = resident(pair, size)
    batches = size // 128
    steps = [pair[-1].launch() for _ in range(1000 // batches)]
    assert all(len(step) == batches for step in steps)
    launch = median(value for step in steps for value in step)
    return dict(launches=len(steps) * batches, launches_per_step=batches, median_launch_us=launch,
                fixed_us=baseline, fixed_fraction=baseline / launch, us_per_env_step=median(map(sum, steps)) / size,
                contacts_per_pose=counts[:len(pair[1])].tolist())


def trace_kernel(model, family):
    """Copy live pair exits in a separate build; never time the instrumented kernel."""
    import nki
    import nki.isa as nisa
    import nki.language as nl
    from neuron_sim.contact.narrowphase import capsule_ellipsoid_frame as _capsule_ellipsoid_frame, native_capsule_cylinder_pair as _native_capsule_cylinder_pair, sphere_ellipsoid_candidates
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.primitives.vector_math import kernel as _math
    from neuron_sim.contact.narrowphase.sphere_cylinder_contacts import kernel as _sphere_cylinder_contacts
    from neuron_sim.contact.narrowphase import seven_family_dispatch as dispatch

    layout = make_contact_layout(model)
    group = next(item for item in layout.families if item.name == family)
    context = _conv.Context(1)
    fields = context.fields
    fields['geom_xpos'] = context.temp(model.ngeom, 3)
    fields['geom_xmat'] = context.temp(model.ngeom, 9)
    fields['pair_hit'] = context.temp(layout.npair, 1, nl.int32)
    context.issue('fill', fields['pair_hit'], fields['pair_hit'], 1.)
    for name, width in zip(CAND, (1, 3, 9), strict=True):
        tile = fields[name] = context.temp(layout.ncand, width)
        context.issue('fill', tile, tile, CONTACT_INACTIVE_DIST if name == 'cand_dist' else 0.)
    exits = {}

    def save(label, *tiles):
        assert label not in exits
        exits[label] = _math._join(context, *tiles)

    def search(result):
        if len(result) == 2:
            save('gjk_simplex_count', result[1])
            save('gjk_simplex', *result[0])
        else:
            save('core_distance', result[1])
            save('core_separated', result[-1])

    with ExitStack() as stack:
        def observe(module, name, capture):
            original = getattr(module, name)

            def traced(*args, **kwargs):
                result = original(*args, **kwargs)
                capture(result)
                return result

            stack.enter_context(patch.object(module, name, traced))

        if family == 'sphere_cylinder':
            masks = iter(('side', 'tiny', 'cap'))
            original_copy = _sphere_cylinder_contacts._copy_vector_if

            def copy_mask(cx, target, source, mask):
                save(next(masks), mask)
                original_copy(cx, target, source, mask)

            stack.enter_context(patch.object(_sphere_cylinder_contacts, '_copy_vector_if', copy_mask))
        else:
            if family == 'sphere_ellipsoid':
                query = sphere_ellipsoid_candidates.deep
                observe(sphere_ellipsoid_candidates.shallow, 'emit', lambda result: save('shallow', *result[:3]))
            elif family == 'capsule_ellipsoid':
                query = _capsule_ellipsoid_frame.pair
                observe(_capsule_ellipsoid_frame, '_core', lambda result: save('core_deep_distance', *result[:2]))
            elif family == 'capsule_cylinder':
                query = _native_capsule_cylinder_pair
            elif family == 'cylinder_cylinder':
                query = dispatch._CYLINDERS[family][0]
            else:
                query = dispatch._ELLIPSOIDS[family]
            observe(query, '_gjk', search)
            observe(query, '_epa', lambda result: save('epa_witness', *result))
        lower = dispatch.emit(context, model, family)
    for name in CAND:
        save(name, fields[name].rows(group.slots.start, group.slots.stop - group.slots.start))
    sizes, types, operations = tuple(context.shapes), tuple(context.dtypes), tuple(context.ops)
    outputs = tuple(tile.slot for tile in exits.values())

    @nki.jit
    def trace(positions, rotations):
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(sizes)]
        nisa.dma_copy(dst=slots[0], src=positions)
        nisa.dma_copy(dst=slots[1], src=rotations)
        lower(slots, operations)
        results = []
        for index in outputs:
            field = nl.ndarray(sizes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=field, src=slots[index])
            results.append(field)
        return tuple(results)

    return _conv.Kernel('trace_' + family, ('geom_xpos', 'geom_xmat'), tuple(exits), 1,
                        context.instructions, context.peak, trace, sizes[:2])


def stages(pair, family):
    _, states, model, _ = pair
    if family.startswith('capsule_'):
        deep = copy(states[0])
        deep.geom_xpos[2] = deep.geom_xpos[1] + np.array([.03, .01, .02], np.float32)
        states = [*states, deep]
    kernel = trace_kernel(model, family)
    args, = kernel.batches(inputs(model, states, 128, np.float32))
    reference = kernel.simulate_batch(*args)
    with patch.object(chip_probe, 'resources', resources):
        actual = Probe(kernel).run(*args)
    result = {}
    for name, chip, simulated in zip(kernel.writes, actual, reference, strict=True):
        assert np.isfinite(chip).all() and np.isfinite(simulated).all(), name
        error = np.abs(chip.astype(np.float64) - simulated)
        result[name] = dict(max_abs=float(error.max()),
                            chip=chip[:len(states)].reshape(len(states), -1).tolist(),
                            simulator=simulated[:len(states)].reshape(len(states), -1).tolist())
    return result


FAMILIES = ('sphere_ellipsoid', 'capsule_ellipsoid', 'capsule_cylinder', 'ellipsoid_cylinder')


@pytest.fixture
def sdf_measure_harness():
    with measure.harness_path():
        yield


def _poses(family, dtype):
    mjm, states = _cases(family, False, dtype)
    mjm.geom_rbound[:] = mjm.geom_rbound.astype(dtype)
    if len(states) == 2:
        deeper = copy(states[0])
        if family == 'capsule_cylinder':
            pos, mat, *_ = cylinder_pose(WITNESSES[0], 'deep', dtype)
            deeper.geom_xpos[[2, 1]] = pos
            deeper.geom_xmat[[2, 1]] = mat
        else:
            deeper.geom_xpos[2] = (deeper.geom_xpos[2] * .95).astype(dtype)
        states.insert(1, deeper)
    for state in states:
        mujoco.mj_collision(mjm, state)
    assert states[0].ncon and states[1].ncon and not states[2].ncon
    assert states[0].contact.dist.min() != states[1].contact.dist.min()
    return mjm, states


def _check_contacts(mjm, states, packed, segment):
    metrics = measure.metrics
    expected = [measure.mjref.contacts(mjm, state) for state in states]
    replay = None
    if packed.dtype == np.float32:
        replay = [metrics.replay32_source(mjm, state.geom_xpos, state.geom_xmat, contacts)
                  for state, contacts in zip(states, expected, strict=True)]
    records = {name: getattr(packed, name) for name in
               ('contact_dist', 'contact_pos', 'contact_frame', 'contact_geom', 'contact_includemargin')}
    spec = measure.segments.get(segment)
    key = measure.segments.tolerance_key(spec, mjm=mjm)
    level = np.dtype(packed.dtype).name
    result = metrics.match_contacts(mjm, expected, records, key, metrics.Tolerances.load(), level, packed.dtype,
                                    family=spec.contact, pointwise=True, replay=replay)
    failures = [item.line() for item in result.results if not item.ok]
    assert not failures, '\n'.join(failures)


def _sdf_measure_exercise(family, level, nenv):
    dtype = np.float64 if level == 'float64' else np.float32
    mjm, examples = _poses(family, dtype)
    states = [examples[index % len(examples)] for index in range(nenv)]
    model = loader.put_model(mjm)
    group = next(item for item in make_contact_layout(model).families if item.name == family)
    segment = 'narrowphase_' + family
    entry = ops.locate(segment, 'kernel')
    data = loader.make_data(model, nenv, dtype)
    data.geom_xpos[:] = np.stack([state.geom_xpos for state in states])
    data.geom_xmat[:] = np.stack([state.geom_xmat for state in states]).reshape(data.geom_xmat.shape)
    data.pair_hit[:] = True
    if 'pair_hit' in entry.BINDING.writes:
        data.pair_hit[:, group.pairs] = False
    data.flags[:] = 1
    data.overflow_count[:] = 3
    for name in CAND:
        table = getattr(data, name)
        table[:] = 7 + np.arange(table.size).reshape(table.shape)
    device = 'sim' if level == 'kernel' else 'reference'
    result = launcher.run_segment(model, data, segment, device=device)
    if device == 'sim':
        assert launcher.last_run()['execution'] == 'simulator'
        kernel = entry.build(model)
        assert (kernel.segment, kernel.reads, kernel.writes) == (segment, entry.BINDING.reads, entry.BINDING.writes)
    outside = np.ones(data.cand_dist.shape[1], bool)
    outside[group.slots] = False
    assert outside.any()
    inactive = result.cand_dist[:, group.slots] == dtype(CONTACT_INACTIVE_DIST)
    for name in CAND:
        value = getattr(result, name)
        np.testing.assert_array_equal(value[:, outside], getattr(data, name)[:, outside])
        if name != 'cand_dist':
            np.testing.assert_array_equal(value[:, group.slots][inactive], 0)
    hit = data.pair_hit.copy()
    if 'pair_hit' in entry.BINDING.writes:
        hit[:, group.pairs] = ~inactive
    np.testing.assert_array_equal(result.pair_hit, hit)
    np.testing.assert_array_equal(result.flags, 1)
    np.testing.assert_array_equal(result.overflow_count, 3)
    packed = compact(model.cast(dtype), result)
    if 'ncon' in entry.BINDING.writes:
        for name in set(entry.BINDING.writes) - set(CAND):
            np.testing.assert_array_equal(getattr(result, name), getattr(packed, name), err_msg=name)
        packed = result
    _check_contacts(mjm, states, packed, segment)
    np.testing.assert_array_equal(inactive, result.cand_dist[:, group.slots] >= 0)


@pytest.mark.usefixtures('sdf_measure_harness')
@pytest.mark.parametrize('family', FAMILIES)
@pytest.mark.parametrize('level,nenv', [('float64', 3), ('float32', 3), ('kernel', 1), ('kernel', 129)])
def test_entry(family, level, nenv):
    _sdf_measure_exercise(family, level, nenv)


@pytest.mark.usefixtures('sdf_measure_harness')
@pytest.mark.parametrize('family', FAMILIES)
@pytest.mark.parametrize('with_plane', [False, True])
def test_same_body_preserves_tables(family, with_plane):
    first, second = family.split('_')
    plane = '<geom type="plane" size="1 1 .1"/>' if with_plane else ''
    model = loader.put_model(mujoco.MjModel.from_xml_string(f'''<mujoco><worldbody>
      {plane}<body><freejoint/>
      <geom type="{first}" size=".05 .09 .08"/><geom type="{second}" size=".06 .1 .07"/>
      </body></worldbody></mujoco>'''))
    assert family not in {group.name for group in make_contact_layout(model).families}
    data = loader.make_data(model, 7, np.float32)
    data.geom_xpos[:] = np.arange(data.geom_xpos.size).reshape(data.geom_xpos.shape)
    segment = 'narrowphase_' + family
    binding = ops.locate(segment, 'static').BINDING
    for name in binding.writes:
        field = getattr(data, name)
        field[:] = (1 + np.arange(field.size)).reshape(field.shape)
    result = launcher.run_segment(model, data, segment, device='sim')
    for name in (*binding.writes, 'geom_xpos'):
        np.testing.assert_array_equal(getattr(result, name), getattr(data, name), err_msg=name)


@pytest.mark.usefixtures('sdf_measure_harness')
def test_capsule_cylinder_mixed_pairs():
    segment = 'narrowphase_capsule_cylinder'
    spec = measure.segments.get(segment)
    xml, = measure.mjref.model_files('primitives')
    indices = (91, 32, 1, 127, 0, 32, 91)
    cases = [measure.runner.build_case(spec, 'primitives', xml, nenv=1, first=index) for index in indices]
    mjm = cases[0].mjm_e
    states = [case.inputs[0] for case in cases]
    mjm.opt.ccd_tolerance = np.float32(mjm.opt.ccd_tolerance)
    for field in (mjm.geom_size, mjm.geom_rbound):
        field[:] = field.astype(np.float32)
    for state in states:
        state.geom_xpos[:] = state.geom_xpos.astype(np.float32)
        state.geom_xmat[:] = state.geom_xmat.astype(np.float32)
        mujoco.mj_collision(mjm, state)
    model = loader.put_model(mjm)
    data = loader.make_data(model, len(states), np.float32)
    data.geom_xpos[:] = np.stack([state.geom_xpos for state in states])
    data.geom_xmat[:] = np.stack([state.geom_xmat for state in states]).reshape(data.geom_xmat.shape)
    data.pair_hit[:] = True
    result = launcher.run_segment(model, data, segment, device='sim')
    _check_contacts(mjm, states, result, segment)
    assert np.all(result.ncon[:2] >= 2)
    for name in (*CAND, 'ncon', 'contact_cand'):
        value = getattr(result, name)
        np.testing.assert_array_equal(value[:2], value[[-1, -2]])


@pytest.mark.usefixtures('sdf_measure_harness')
def test_missing_candidate_is_detected(monkeypatch):
    from neuron_sim.contact.narrowphase import capsule_ellipsoid_record_store as store

    monkeypatch.setattr(store, 'emit', lambda *args: None)
    with pytest.raises(AssertionError, match='contact_set'):
        _sdf_measure_exercise('capsule_ellipsoid', 'kernel', 1)


class RepeatAdapter(measure.ResidentAdapter):
    def run_segment(self, model, data, segment, *, device='reference'):
        from neuron_sim.runtime import device as _device

        if device != 'trn':
            return super().run_segment(model, data, segment, device=device)
        snapshots = []
        for _ in range(2):
            result = super().run_segment(model, data, segment, device=device)
            assert isinstance(result, _device.DeviceData)
            launch, = launcher.last_run()['launches']
            assert (launch['kernel'], launch['executed'], launch['nenv']) == (segment, 'chip', 128)
            fields = self.get_data(model, result)
            assert all(value.size and np.isfinite(value).all() for value in fields.values())
            snapshots.append({name: value.tobytes() for name, value in fields.items()})
        assert snapshots[0] == snapshots[1]
        return result
