"""Static-pose broadphase: the reference against closed forms and MuJoCo C contacts, then the kernel.

Frozen broadphase rows replay only the two pose fields, not contacts. The reference is checked on
closed-form bounding volumes, on world-AABB rounding for a rotated box and a sphere on its y axis, on
the first slot of each pair and on coverage of live MuJoCo C contacts. The kernel is checked against
the reference, and on both directions of CCD slot rebinding.
"""

from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.contact.core import contact_params
from neuron_sim.contact.core.broadphase import reference
from neuron_sim.contact.core.broadphase import reference as broadphase
from neuron_sim.contact.core.broadphase import reference as numpy_ref
from neuron_sim.contact.core.broadphase import static
from neuron_sim.contact.core.broadphase import static as static_broadphase
from neuron_sim.contact.core.mesh import make_convex
from neuron_sim.contact.hfield.hfield_sphere_slot_ranges import hfield_sphere_slot_ranges
from neuron_sim.runtime import loader
from neuron_sim.runtime.layout_contact import make_contact_layout
from tests.runtime.test_cylinder_cap_mode_cardinality import XML
from tests.support import compiled
from tests.support import fixtures as testing

SCENE = '''<mujoco><worldbody>
  <geom name="left" type="box" size=".5 .25 .25" euler="0 0 30"/>
  <geom name="right" size=".4" pos="3 0 0"/>
  <body><freejoint/><geom name="probe" size=".2"/></body>
</worldbody></mujoco>'''
READS = reference.BINDING.reads


@pytest.fixture(scope='module')
def packet(tmp_path_factory):
    mjm = mujoco.MjModel.from_xml_string(SCENE)
    sources = testing.states(mjm, 2, seed=34)
    for source, xpos in zip(sources, (3., 0.), strict=True):
        source.qpos[:3] = (xpos, 0., 0.)
        mujoco.mj_kinematics(mjm, source)
    model = loader.put_model(mjm)
    poses = loader.put_data(mjm, sources, model, np.float32)
    rows = np.arange(129) % 2
    rows[0] = rows[127]
    inputs = {name: getattr(poses, name)[rows] for name in READS}
    data = loader.make_data(model, len(rows), np.float32).replace(**inputs)
    original = dict(inputs, xml=np.array(SCENE), pair_geom=make_contact_layout(model).pair_geom,
                    pair_hit=reference.run(model, data).pair_hit)
    path = tmp_path_factory.mktemp('inputs') / 'broadphase.npz'
    np.savez(path, **original)
    with np.load(path, allow_pickle=False) as archive:
        restored = dict(archive)
    assert restored.keys() == original.keys()
    for name, value in original.items():
        actual = restored[name]
        assert (actual.shape, actual.dtype) == (value.shape, value.dtype), name
        assert actual.tobytes() == value.tobytes(), name
    return restored


def scene(packet):
    mjm = mujoco.MjModel.from_xml_string(packet['xml'].item())
    return mjm, loader.put_model(mjm)


def column(pairs, first, second):
    matches = np.flatnonzero(np.all(pairs == (first, second), axis=1))
    assert len(matches) == 1, (first, second)
    return matches.item()


def test_boundary_witnesses(packet):
    mjm, _ = scene(packet)
    probe = mjm.geom('probe').id
    pairs = packet['pair_geom']
    left = column(pairs, probe, mjm.geom('left').id)
    right = column(pairs, mjm.geom('right').id, probe)
    np.testing.assert_array_equal(packet['pair_hit'][127:129, [left, right]], [[True, False], [False, True]])


def check_hits(actual, pairs, packet, count):
    expected = packet['pair_hit'][:count]
    assert actual.shape == expected.shape == (count, len(pairs))
    assert actual.dtype == np.int32 and expected.dtype == np.bool_
    assert len(pairs) == len(packet['pair_geom'])
    for index, (first, second) in enumerate(packet['pair_geom']):
        observed = actual[:, column(pairs, first, second)]
        np.testing.assert_array_equal(observed, expected[:, index], err_msg=f'pair_hit ({first}, {second})')


def replay(model, packet, count, backend, folder):
    import nki

    from neuron_sim.contact.core.broadphase import kernel as broadphase
    from tests.support import kernel_contract_checks as _testing

    data = loader.make_data(model, count, np.float32).replace(**{name: packet[name][:count] for name in READS})
    kernel = broadphase.build(model, G=1)
    if backend == 'trn2_bir':
        compiler = compiled.fresh()
    chunks = []
    for batch, args in enumerate(kernel.batches(data)):
        if backend == 'nki':
            with _testing.simulator_only():
                hit, _ = nki.simulate(kernel.function)(*args)
        else:
            neff, (hit, _) = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder / str(batch)),
                                                   simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
        assert hit.shape == (128, 1, make_contact_layout(model).npair, 1)
        chunks.append(hit[:min(128, count - batch * 128), 0, :, 0])
    return np.concatenate(chunks)


@pytest.mark.simulator
@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('backend', ['nki', pytest.param('trn2_bir', marks=pytest.mark.compiled)])
def test_replay(packet, backend, count, tmp_path):
    _, model = scene(packet)
    check_hits(replay(model, packet, count, backend, tmp_path), make_contact_layout(model).pair_geom, packet, count)


@pytest.mark.simulator
@pytest.mark.parametrize('fault', ['flip_candidate', 'duplicate_boundary'])
def test_reject_fault(packet, fault, tmp_path):
    mjm, model = scene(packet)
    inputs = packet.copy()
    if fault == 'duplicate_boundary':
        for name in READS:
            inputs[name] = packet[name].copy()
            inputs[name][128] = inputs[name][127]
    actual = replay(model, inputs, 129, 'nki', tmp_path)
    pairs = make_contact_layout(model).pair_geom
    if fault == 'flip_candidate':
        actual[127, column(pairs, mjm.geom('probe').id, mjm.geom('left').id)] ^= 1
    with pytest.raises(AssertionError, match='pair_hit'):
        check_hits(actual, pairs, packet, 129)


MODELS = ('humanoid', 'boxstack', 'sensor')


def _scene(fixed, moving, positions, extra=''):
    mjm = mujoco.MjModel.from_xml_string(f'<mujoco>{extra}<worldbody>{fixed}<body><freejoint/>{moving}'
                                         '</body></worldbody></mujoco>')
    sources = [mujoco.MjData(mjm) for _ in positions]
    for source, xyz in zip(sources, positions, strict=True):
        source.qpos[:3] = xyz
        mujoco.mj_kinematics(mjm, source)
    model = loader.put_model(mjm)
    return model, loader.put_data(mjm, sources, model, np.float32)


def _check(kernel, data, mask, pairs, launch=True):
    """``launch=False``: the scene has no candidate pair (pair_hit and broadphase_geom are empty), so nothing
    launches."""
    from tests.support import kernel_contract_checks as _testing

    with _testing.simulator_only(launch):
        result = kernel.simulate(data)
    assert result.pair_hit.dtype == np.bool_
    assert result.broadphase_geom.dtype == np.int32
    np.testing.assert_array_equal(result.pair_hit, mask)
    np.testing.assert_array_equal(result.broadphase_geom, np.where(mask[..., None], pairs, -1))


def _compile(kernel, data, folder):
    compiler = compiled.fresh()
    neff, outputs = compiler.compile_trn2(kernel.function, *next(kernel.batches(data)), artifacts_dir=str(folder),
                                          simulate_compiled=True)
    assert neff
    return tuple(array.reshape((-1, *getattr(data, name).shape[1:]))[:data.nenv]
                 for name, array in zip(kernel.writes, outputs, strict=True))


@pytest.mark.simulator
@pytest.mark.compiled
def test_rounded_sphere(tmp_path):
    from neuron_sim.contact.core.broadphase import kernel as broadphase

    sphere = '<geom size=".5"/>'
    model, data = _scene(sphere, sphere, [(1, 3 / 8192, 0), (1, 4 / 8192, 0), (12, 0, 0)])
    kernel = broadphase.build(model)
    mask = np.array([[True], [False], [False]])
    pairs = np.array([[0, 1]])
    _check(kernel, data, mask, pairs)
    hit, geom = _compile(kernel, data, tmp_path)
    np.testing.assert_array_equal(hit, mask)
    np.testing.assert_array_equal(geom, np.where(mask[..., None], pairs, -1))


@pytest.mark.simulator
@pytest.mark.compiled
def test_aabb_strides(tmp_path):
    from neuron_sim.contact.core.broadphase import kernel as broadphase

    box = ('<geom type="box" size=".65 .31 .27" '
           'quat=".18817375576319426 -.6422275881713418 .4634306030554158 .5808325393650813"/>')
    heights = np.array([.7353337407112122, .5, .8], np.float32)
    model, data = _scene(box, '<geom size=".125"/>', [(0, height, 0) for height in heights])
    products = abs(data.geom_xmat[0, 0, 1]) * np.array([.65, .31, .27], np.float32)
    mask = (heights <= ((products[0] + products[1]) + products[2]) + np.float32(.125))[:, None]
    pairs = np.array([[1, 0]])
    kernel = broadphase.build(model)
    contiguous, fortran = np.ascontiguousarray(data.geom_xmat), np.asfortranarray(data.geom_xmat)
    assert contiguous.strides != fortran.strides
    for mat in (contiguous, fortran):
        _check(kernel, data.replace(geom_xmat=mat), mask, pairs)
    hit, geom = _compile(kernel, data, tmp_path)
    np.testing.assert_array_equal(hit, mask)
    np.testing.assert_array_equal(geom, np.where(mask[..., None], pairs, -1))


@pytest.mark.simulator
def test_plane():
    from neuron_sim.contact.core.broadphase import kernel as broadphase

    model, data = _scene('<geom type="plane" size="1 1 .1" euler="0 90 0"/>', '<geom size=".5"/>',
                         [(2, 0, 0), (.4, 8, 0), (-8, 0, 0)])
    _check(broadphase.build(model), data, np.array([[False], [True], [True]]), [[0, 1]])


@pytest.mark.simulator
def test_hfield():
    from neuron_sim.contact.core.broadphase import kernel as broadphase

    model, data = _scene('<geom type="hfield" hfield="terrain" euler="0 90 0"/>', '<geom size=".25"/>',
                         [(2.2, 1.2, 1.2), (-1, 0, 0)],
                         '<asset><hfield name="terrain" nrow="2" ncol="2" size="1 1 2 .25"/></asset>')
    _check(broadphase.build(model), data, np.array([[True], [False]]), [[0, 1]])


@pytest.mark.simulator
def test_cross_512():
    from neuron_sim.contact.core.broadphase import kernel as broadphase

    geoms = ''.join(f'<geom size=".25" pos="{index % 4} 0 0"/>' for index in range(23))
    model, data = _scene(geoms, geoms, [(0, 0, 0)])
    pairs = static.tables(model)[0]
    assert len(pairs) == 529
    mask = ((pairs[:, 0] % 4) == ((pairs[:, 1] - 23) % 4))[None]
    assert mask[:, 512:].any() and not mask[:, 512:].all()
    _check(broadphase.build(model), data, mask, pairs)


@pytest.mark.simulator
def test_empty():
    from neuron_sim.contact.core.broadphase import kernel as broadphase

    model, data = _scene('<geom size=".5" contype="0" conaffinity="0"/>', '<geom size=".5"/>', [(0, 0, 0)])
    _check(broadphase.build(model), data, np.empty((1, 0), bool), np.empty((0, 2), np.int32), launch=False)


@pytest.mark.simulator
def test_fusion_needs_no_geom_ids():
    import nki.language as nl

    from neuron_sim.contact.core.broadphase import kernel as broadphase
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    model, _ = _testing.fixture('broadphase', 'boxstack', 1, 104)
    model = model.cast(np.float32)
    local, bounds, pairs = static.coefficients(model)
    cx = _conv.Context(4)
    cx.fields['geom_xpos'] = cx.temp(model.ngeom, 3)
    cx.fields['geom_xmat'] = cx.temp(model.ngeom, 9)
    cx.fields['pair_hit'] = cx.temp(len(pairs), 1, nl.int32)
    constants = (cx.temp(*local.shape), cx.temp(*bounds.shape))
    resident = cx.live
    broadphase.emit(cx, model, constants)
    assert cx.live == resident < cx.peak
    assert cx.instructions['DMA'] == 0
    assert 'broadphase_geom' not in cx.fields
    assert not any(op == 'copy_if' for op, *_ in cx.ops)


@pytest.mark.simulator
@pytest.mark.parametrize('name', MODELS)
def test_fields(name):
    from neuron_sim.contact.core.broadphase import kernel as broadphase
    from tests.support import kernel_contract_checks as _testing

    assert broadphase.BINDING is static.BINDING is numpy_ref.BINDING
    _testing.check_against_reference('broadphase', name, 128, 1, 104)


@pytest.mark.simulator
def test_batch_width():
    from tests.support import kernel_contract_checks as _testing

    _testing.check_against_reference('broadphase', 'boxstack', 256, 2, 105)


@pytest.mark.simulator
def test_padding():
    from tests.support import kernel_contract_checks as _testing

    _testing.check_padding('broadphase', 'boxstack')


@pytest.mark.simulator
@pytest.mark.parametrize('name', MODELS)
@pytest.mark.parametrize('group', (1, 4))
def test_capacity(name, group):
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_capacity('broadphase', name, group) > 0


@pytest.mark.compiled
@pytest.mark.parametrize('name', MODELS)
@pytest.mark.parametrize('group', (1, 4))
def test_compiled_fields(name, group, tmp_path):
    from neuron_sim.contact.core.broadphase import kernel as broadphase
    from tests.support import kernel_contract_checks as _testing

    model, data = _testing.fixture('broadphase', name, 7, 106)
    kernel = broadphase.build(model, group)
    reference = numpy_ref.run(model, data)
    outputs = _compile(kernel, data, tmp_path)
    for field, result in zip(kernel.writes, outputs, strict=True):
        np.testing.assert_array_equal(result, getattr(reference, field))


def _broadphase_ccd_rebind_kernel_scene(native, nenv, moving):
    spec = mujoco.MjSpec.from_string(XML)
    spec.pairs[0].name = 'cap'
    for name, offset, margin, gap in (
        ('far', 5, 0, 0), ('farther', 6, 0, 0), ('left', 7, .02, .01),
        ('probe', .6, .08, .12), ('right', -.5, .04 if native else .01, .02),
    ):
        spec.worldbody.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                                size=[.25, .25, 0], pos=[offset, 0, .55])
        spec.add_pair(name=name, geomname1=name, geomname2='tip', margin=margin, gap=gap)
    mjm = spec.compile()
    if not native:
        mjm.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_NATIVECCD
    model = loader.put_model(mjm).cast(np.float32)
    state = mujoco.MjData(mjm)
    state.qpos[2] = .55
    mujoco.mj_kinematics(mjm, state)
    data = loader.make_data(model, nenv, np.float32)
    data.geom_xpos[:] = state.geom_xpos
    data.geom_xmat[:] = state.geom_xmat.reshape(-1, 3, 3)
    if moving:
        data.geom_xpos[::3, mjm.geom('probe').id, 0] = .75
        data.geom_xpos[1::2, mjm.geom('right').id, 0] = -.7
    return model, data, mjm.pair('probe').id


def _reference(model, data, ids, margin):
    """The pair test for upright cylinders with origin-centered local boxes."""
    first, second = model.pair_geom1[ids], model.pair_geom2[ids]
    delta = data.geom_xpos[:, second] - data.geom_xpos[:, first]
    extent = model.geom_aabb[:, 3:]
    box = np.all(np.abs(delta) <= extent[first] + extent[second] + margin[:, None], axis=-1)
    radius = model.geom_rbound[first] + model.geom_rbound[second] + margin
    hit = box & (np.linalg.vector_norm(delta, axis=-1) <= radius)
    pairs = np.column_stack((first, second))
    return dict(pair_hit=hit, broadphase_geom=np.where(hit[..., None], pairs, -1))


def _run(kernel, data, compiled, folder):
    inputs, = kernel.batches(data)
    if compiled:
        from tests.support.compiled import namespace

        compile_trn2 = namespace()['compile_trn2']
        neff, outputs = compile_trn2(kernel.function, *inputs, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    else:
        from tests.support import kernel_contract_checks as _testing

        with _testing.simulator_only():
            outputs = kernel.simulate_batch(*inputs)
    return {name: array.reshape(-1, *getattr(data, name).shape[1:])[:data.nenv]
            for name, array in zip(kernel.writes, outputs, strict=True)}


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('moving', [False, True], ids=['fixed', 'moving'])
def test_ccd_rebind(compiled, nenv, moving, tmp_path):
    from neuron_sim.contact.core.broadphase import kernel as broadphase

    previous = None
    for step, native in enumerate((True, False, True)):
        model, data, probe = _broadphase_ccd_rebind_kernel_scene(native, nenv, moving)
        layout = make_contact_layout(model)
        ids = layout.pair_id
        assert np.all(ids >= 0)
        target, = np.flatnonzero(ids == probe)
        intervals = {pair: (start, width) for entries in layout.candidates.values()
                     for pair, start, width in entries}
        start, width = intervals[target]
        assert width == (4 if native else 5)
        margin = model.pair_margin[ids] + model.pair_gap[ids]
        expected = _reference(model, data, ids, margin)
        hits = expected['pair_hit'][:, target]
        if moving and nenv > 1:
            assert hits.any() and not hits.all()
        if previous is not None:
            stale, = (pair for pair, (begin, size) in intervals.items() if begin <= previous < begin + size)
            assert abs(stale - target) == 1
            if not moving:
                wrong = margin.copy()
                wrong[target] = margin[stale]
                assert np.all(hits != _reference(model, data, ids, wrong)['pair_hit'][:, target])
        previous = start
        kernel = broadphase.build(model, (nenv + 127) // 128)
        actual = _run(kernel, data, compiled, tmp_path / str(step))
        testing.assert_fields(actual, expected, 'broadphase', dtype=np.float32)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('height', [.7353337407112122, .5, .8], ids=['edge', 'inside', 'outside'])
def test_world_aabb_layout(dtype, height):
    mjm = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
        <geom type="box" size=".65 .31 .27"
              quat=".18817375576319426 -.6422275881713418 .4634306030554158 .5808325393650813"/>
        <body><freejoint/><geom type="sphere" size=".125"/></body>
        </worldbody></mujoco>''')
    source = mujoco.MjData(mjm)
    source.qpos[1] = height
    sources = testing.staged(mjm, [source], 'mj_kinematics')
    model = loader.put_model(mjm)
    data = loader.put_data(mjm, sources, model, dtype)
    c_mat = np.ascontiguousarray(data.geom_xmat)
    f_mat = np.asfortranarray(data.geom_xmat)
    assert c_mat.flags.c_contiguous and f_mat.flags.f_contiguous
    assert c_mat.strides != f_mat.strides
    assert c_mat.tobytes(order='C') == f_mat.tobytes(order='C')

    row = sources[0].geom_xmat[0].reshape(3, 3)[1].astype(dtype)
    half = mjm.geom_size[0].astype(dtype)
    products = [abs(entry) * length for entry, length in zip(row, half, strict=True)]
    extent_y = (products[0] + products[1]) + products[2]
    hit = dtype(height) <= extent_y + dtype(.125)
    want = dict(pair_hit=np.array([[hit]]), broadphase_geom=np.array([[[1, 0] if hit else [-1, -1]]]))
    for matrix in (c_mat, f_mat):
        result = broadphase.run(model, data.replace(geom_xmat=matrix))
        testing.assert_fields(vars(result), want, 'broadphase')


def prism_layout(model, layout):
    assets = model.geom_dataid[layout.pair_geom[:, 0]]
    ranges, stop = hfield_sphere_slot_ranges(make_convex(model).hfields, assets)
    candidates = {(*layout.pair_geom[pair], layout.pair_dim[pair]): ((pair, slots.start, len(slots)),)
                  for pair, slots in reversed(list(enumerate(ranges)))}
    return replace(layout, candidates=candidates, ncand=stop,
                   contact_dim=np.repeat(layout.pair_dim, [len(slots) for slots in ranges]),
                   families=(replace(layout.families[0], slots=slice(0, stop)),))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('per_prism', [True, False], ids=['per-prism', 'native-window'])
def test_pair_start(dtype, per_prism, monkeypatch):
    mjm = mujoco.MjModel.from_xml_string('''<mujoco><asset>
      <hfield name="dense" nrow="3" ncol="4" size="1 1 1 .25"/>
      <hfield name="small" nrow="2" ncol="2" size="1 1 1 .25"/></asset>
      <worldbody><geom name="first" type="hfield" hfield="dense"/>
        <geom name="second" type="hfield" hfield="small"/>
        <body><freejoint/><geom name="ball" size=".25"/></body></worldbody>
      <contact><pair geom1="first" geom2="ball" margin=".025" gap=".1"/>
        <pair geom1="second" geom2="ball" margin=".15" gap=".225"/></contact></mujoco>''')
    mjm.pair_margin[:] = mjm.pair_margin.astype(dtype)
    mjm.pair_gap[:] = mjm.pair_gap.astype(dtype)
    model = loader.put_model(mjm).cast(dtype)
    layout = make_contact_layout(model)
    if per_prism:
        layout = prism_layout(model, layout)
        for consumer in (contact_params, static_broadphase):
            monkeypatch.setattr(consumer, 'make_contact_layout', lambda _: layout)
    intervals = sorted((pair, start, start + width) for entries in layout.candidates.values()
                       for pair, start, width in entries)
    assert intervals == [(0, 0, 12), (1, 12, 14)]
    pairs, _, _, detection, _ = static_broadphase.tables(model)
    np.testing.assert_array_equal(pairs, np.column_stack((mjm.pair_geom1, mjm.pair_geom2)))
    testing.assert_fields({'contact_dist': detection}, {'contact_dist': mjm.pair_margin + mjm.pair_gap},
                          'contact_assemble', dtype=dtype)

    sources = [mujoco.MjData(mjm) for _ in range(3)]
    for source, xpos in zip(sources, (1.25, 1.5, 1.75), strict=True):
        source.qpos[0] = dtype(xpos)
    data = loader.put_data(mjm, testing.staged(mjm, sources, 'mj_kinematics'), model, dtype)
    result = broadphase.run(model, data)
    hits = np.array([[True, True], [False, True], [False, False]])
    expected_geom = np.where(hits[..., None], [[0, 2], [1, 2]], -1)
    testing.assert_fields(vars(result), {'pair_hit': hits, 'broadphase_geom': expected_geom}, 'broadphase', dtype=dtype)


def reference_scene(fixed, moving, extra='', pair=''):
    return mujoco.MjModel.from_xml_string(f'''<mujoco>{extra}<worldbody>
        <geom name="fixed" {fixed}/><body><freejoint/><geom name="moving" {moving}/></body>
        </worldbody>{pair}</mujoco>''')


def check_positions(mjm, positions, expected, dtype):
    model = loader.put_model(mjm)
    sources = testing.states(mjm, len(positions))
    for source, pos in zip(sources, positions, strict=True):
        source.qpos[:3] = pos
        source.qpos[3:] = (1, 0, 0, 0)
    sources = testing.staged(mjm, sources, 'mj_kinematics')
    data = loader.put_data(mjm, sources, model, dtype)
    result = broadphase.run(model, data)
    hits = np.array(expected, dtype=bool)[:, None]
    pairs = make_contact_layout(model).pair_geom
    assert result.pair_hit.dtype == bool
    want = dict(pair_hit=hits, broadphase_geom=np.where(hits[..., None], pairs, -1))
    testing.assert_fields(vars(result), want, 'broadphase')
    for env, source in enumerate(sources):
        single = broadphase.run(model, loader.put_data(mjm, [source], model, dtype))
        testing.assert_fields(vars(single), {key: getattr(result, key)[env:env+1] for key in want}, 'broadphase')


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_sphere_margin(dtype):
    mjm = reference_scene('size=".25"', 'size=".25"', pair='''<contact>
        <pair geom1="fixed" geom2="moving" margin=".125" gap=".125"/></contact>''')
    edge = dtype(.75)
    positions = [(value, 0, 0) for value in (100, np.nextafter(edge, dtype(1)), edge, np.nextafter(edge, dtype(0)))]
    check_positions(mjm, [*positions, (.6, .6, 0)], [False, False, True, True, False], dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_plane_capsule(dtype):
    mjm = reference_scene('type="plane" size="1 1 .1" euler="0 90 0"', 'type="capsule" size=".125 .375"')
    check_positions(mjm, [(2, 0, 0), (.4, 5, 0), (-8, 0, 0)], [False, True, True], dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_rotated_long_box(dtype):
    mjm = reference_scene('type="box" size="2 .25 .25" euler="0 0 45"', 'size=".125"')
    check_positions(mjm, [(1.55, 0, 0), (1.8, 0, 0)], [True, False], dtype)


def test_hfield_rotated_offset():
    mjm = reference_scene('type="hfield" hfield="terrain" euler="0 90 0"', 'size=".25"',
                          '<asset><hfield name="terrain" nrow="2" ncol="2" size="1 1 2 .25"/></asset>')
    check_positions(mjm, [(2.2, 1.2, 1.2), (-1, 0, 0)], [True, False], np.float64)


def test_empty_table():
    mjm = reference_scene('size=".5" contype="0" conaffinity="0"', 'size=".5"')
    model = loader.put_model(mjm)
    result = broadphase.run(model, loader.make_data(model, 5))
    assert result.pair_hit.shape == (5, 0) and result.broadphase_geom.shape == (5, 0, 2)


def test_speculative_rejected():
    mjm = reference_scene('size=".5"', 'size=".5"', '<option><flag speculative="enable"/></option>')
    with pytest.raises(NotImplementedError, match='(?i)speculative'):
        model = loader.put_model(mjm)
        broadphase.run(model, loader.make_data(model, 1))


@pytest.mark.parametrize('name', ['humanoid', 'boxstack', 'sensor'])
def test_contacts_200_steps(name):
    mjm = testing.model(name)
    model = loader.put_model(mjm)
    source = mujoco.MjData(mjm)
    data = loader.make_data(model, 1)
    count = 0
    for step in range(200):
        mujoco.mj_step(mjm, source)
        result = broadphase.run(model, data.replace(geom_xpos=source.geom_xpos[None],
                                geom_xmat=source.geom_xmat.reshape(1, -1, 3, 3)))
        kept = {tuple(sorted(pair)) for pair in result.broadphase_geom[0, result.pair_hit[0]]}
        contacts = {tuple(sorted(pair)) for pair in source.contact.geom}
        assert contacts <= kept, (step, contacts - kept)
        count += source.ncon
    assert count > 0
