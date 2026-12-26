"""Face-path replay; the whole-set reference comes from the convex face selection tests."""

from functools import lru_cache
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.contact.convex_ccd.narrowphase_convex_convex import reference as numpy_ref
from tests.contact.convex_ccd.test_convex_face_selection import SEGMENT, _ids, _legal_groups, _match


def _pentagon(angle):
    angles = angle + np.arange(5) * (2 * np.pi / 5)
    return np.column_stack((np.cos(angles), np.sin(angles)))


PHI = (1 + np.sqrt(5)) / 2
HEIGHT = 1 + (PHI - 1) / 2
OFFSETS = ((0., 0.), (.79, .27))
NAMES = ('contact_dist', 'contact_pos', 'contact_frame')


def _mesh(name, scale):
    rings = []
    for radius, angle, height in ((1, 0, HEIGHT), (PHI, 0, HEIGHT-1),
                                  (PHI, np.pi/5, 1-HEIGHT), (1, np.pi/5, -HEIGHT)):
        rings.append(np.column_stack((radius * _pentagon(angle), np.full(5, height))))
    vertices = ' '.join(map(str, (scale * np.concatenate(rings)).ravel()))
    return f'<mesh name="{name}" vertex="{vertices}"/>'


def _intersection(offset):
    """Independent half-plane intersections of the two known world-space pentagons."""
    fixed, moving = 1.25 * _pentagon(0), .625 * _pentagon(np.pi/5) + offset
    vertices = np.concatenate((fixed, moving))
    edges = np.concatenate([np.roll(poly, -1, axis=0) - poly for poly in (fixed, moving)])
    normals = np.column_stack((edges[:, 1], -edges[:, 0]))
    bounds = (vertices * normals).sum(axis=1)
    points = []
    for pair in combinations(range(10), 2):
        subset = list(pair)
        if abs(np.linalg.det(normals[subset])) > 1e-10:
            point = np.linalg.solve(normals[subset], bounds[subset])
            if (normals @ point <= bounds + 1e-12).all():
                points.append(point)
    points = np.stack(points)
    relative = points - points.mean(axis=0)
    points = points[np.argsort(np.arctan2(relative[:, 1], relative[:, 0]))]
    return np.column_stack((points, np.full(len(points), 1.25 * HEIGHT - .0625)))


@lru_cache
def replay(case, dtype):
    offset = OFFSETS[case]
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco><asset>{_mesh('base', 1.25)}{_mesh('tip', .625)}</asset>
        <worldbody><geom type="mesh" mesh="base"/><body><freejoint/><geom type="mesh" mesh="tip"/>
        </body></worldbody></mujoco>''')
    np.testing.assert_array_equal(mjm.mesh_polynum, [12, 12])
    state = mujoco.MjData(mjm)
    state.qpos[:3] = (*offset, 1.875 * HEIGHT - .125)
    mujoco.mj_kinematics(mjm, state)
    model = loader.put_model(mjm)
    data = loader.make_data(model, 1, dtype).replace(geom_xpos=state.geom_xpos[None].astype(dtype),
            geom_xmat=state.geom_xmat.reshape(1, 2, 3, 3).astype(dtype))
    state.geom_xpos[:] = data.geom_xpos[0]
    state.geom_xmat[:] = data.geom_xmat[0].reshape(2, 9)
    mjm.mesh_polynormal[:] = mjm.mesh_polynormal.astype(dtype)
    mujoco.mj_collision(mjm, state)
    assert state.ncon == 4 and (state.contact.dist < 0).all()
    reference = {key: getattr(state.contact, key.removeprefix('contact_')).copy() for key in NAMES}
    polygon = _intersection(offset)
    groups = _legal_groups(polygon)
    assert len(polygon) > 4 and (len(groups) > 1 if case == 0 else len(groups) == 1)
    assert tuple(sorted(_ids(reference['contact_pos'], polygon))) in groups

    observed = []
    reduce = numpy_ref._reduce

    def observe(poly, mask, edge, ends):
        assert not edge.any()
        observed.append((poly.reshape(-1, 3), mask.ravel()))
        return reduce(poly, mask, edge, ends)

    with patch.object(numpy_ref, '_reduce', observe):
        result = numpy_ref.run(model, data)
    contour, mask = observed.pop()
    assert not observed and mask.sum() == len(polygon) and result.ncon.item() == 4
    actual = {key: getattr(result, key)[0, :4].reshape(value.shape) for key, value in reference.items()}
    _match(actual, reference, polygon, groups, dtype)

    live = np.flatnonzero(mask)
    records = {key: [] for key in NAMES}
    for start in range(0, len(live), 4):
        ids = live[start:start + 4]
        selected = np.resize(ids, 4).reshape(1, 1, 4)
        with patch.object(numpy_ref, '_reduce', return_value=selected):
            result = numpy_ref.candidates(model, data)
        for key in NAMES:
            records[key].append(getattr(result, key.replace('contact_', 'cand_'))[0, :len(ids)].reshape(len(ids), -1))
    return contour[mask], [np.concatenate(records[key]) for key in NAMES], polygon, groups, reference


@pytest.mark.parametrize('case', [0, 1], ids=['symmetric', 'offset'])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_reference(case, dtype):
    replay(case, dtype)


def _batch(nenv, width):
    group = (nenv + 127) // 128
    args = [np.full((128 * group, rows, width), 0 if index == 1 else np.nan,
                    np.int32 if index == 1 else np.float32) for index, rows in enumerate((3, 1, 1, 3, 9))]
    for env in range(nenv):
        contour, records, *_ = replay(env % 2, np.float32)
        slots = np.roll(np.arange(width), env % width)[:len(contour)]
        args[0][env][:, slots] = contour.T
        args[1][env, :, slots] = 1
        for arg, field in zip(args[2:], records, strict=True):
            arg[env][:, slots] = field.T
        if env % 4 == 2:
            rng = np.random.default_rng(167 + env)
            count = rng.integers(5, width + 1)
            angles = np.sort(rng.uniform(0, 2*np.pi, count))
            poly = np.column_stack((np.cos(angles), np.sin(angles))) @ rng.normal(size=(2, 3))
            slots = np.sort(rng.choice(width, count, replace=False))
            args[1][env] = 0
            args[1][env, :, slots] = 1
            args[0][env][:, slots] = poly.T
            for arg in args[2:]:
                arg[env][:, slots] = rng.normal(size=(arg.shape[1], count))
        if env % 4 == 3:
            args[1][env, :, slots[(env // 4) % 5:]] = 0
    return tuple(arg.reshape(128, group, *arg.shape[1:]) for arg in args)


def _check(got, env, args):
    from tests.support import kernel_contract_checks as _testing

    case = env % 2
    _, _, polygon, groups, reference = replay(case, np.float32)
    valid, *fields = (value.reshape(-1, value.shape[2], 4)[env].T for value in got)
    mask = args[1].reshape(-1, args[1].shape[-1])[env].astype(bool)
    np.testing.assert_array_equal(valid.ravel(), np.arange(4) < min(4, mask.sum()))
    keep = valid.ravel().astype(bool)
    actual = {key: field[keep].reshape(-1, *reference[key].shape[1:])
              for key, field in zip(NAMES, fields, strict=True)}
    source = [arg.reshape(-1, *arg.shape[2:])[env].T[mask] for arg in args[2:]]
    if not keep.any():
        return np.zeros(3)
    indices = _ids(actual['contact_pos'], source[1])
    assert len(set(indices)) == keep.sum(), 'duplicate source record'
    want = {key: field[indices].reshape(actual[key].shape) for key, field in zip(NAMES, source, strict=True)}
    def candidates(fields):
        return {key.replace('contact_', 'cand_'): value for key, value in fields.items()}

    _testing.assert_kernel_fields(SEGMENT, '*', candidates(actual), candidates(want))
    for key in NAMES:
        np.testing.assert_array_equal(actual[key], want[key])
    if env % 4 == 2:
        points = args[0].reshape(-1, *args[0].shape[2:])[env].T[mask].astype(np.float64)
        quads = np.array(list(combinations(range(len(points)), 4)))
        first, second, third, fourth = points[quads].transpose(1, 0, 2)
        areas = np.square(np.cross(third-first, fourth-second)).sum(axis=1)
        legal = quads[areas.max() - areas <= 16 * np.finfo(np.float32).eps * areas.max()]
        assert np.any((legal == np.sort(indices)).all(axis=1))
    if env % 4 in (0, 1):
        _match(actual, reference, polygon, groups, np.float32)
        indices = _ids(actual['contact_pos'], polygon)
        ref_ids = _ids(reference['contact_pos'], polygon)
        if set(indices) == set(ref_ids):
            ordered = (indices[:, None] == ref_ids).argmax(axis=1)
            aligned = {key: value[ordered] for key, value in reference.items()}
        else:
            aligned = {key: np.repeat(value[:1], 4, axis=0) for key, value in reference.items()}
            aligned['contact_pos'] = polygon[indices]
        rounded = {key: val.astype(np.float32) for key, val in aligned.items()}
        _testing.assert_kernel_fields(SEGMENT, '*', actual, rounded)
        return [np.abs(actual[key] - aligned[key]).max() for key in NAMES]
    return np.zeros(3)


@pytest.mark.parametrize(('nenv', 'compiled'), [pytest.param(1, False, marks=pytest.mark.simulator),
                                                pytest.param(7, False, marks=pytest.mark.simulator),
                                                pytest.param(129, False, marks=pytest.mark.simulator),
                                                pytest.param(7, True, marks=pytest.mark.compiled),
                                                pytest.param(129, True, marks=pytest.mark.compiled)])
def test_device(nenv, compiled, tmp_path):
    from neuron_sim.contact.convex_ccd import convex_face_four as face
    from tests.support import kernel_contract_checks as _testing

    args = _batch(nenv, 12 if nenv > 128 else 8)
    kernel = face.build(G=args[0].shape[1], width=args[0].shape[3])
    if compiled:
        from tests.support import compiled as compiled_support

        compiler = compiled_support.fresh()
        neff, got = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
        assert Path(neff).stat().st_size
    else:
        with _testing.simulator_only():
            got = kernel.simulate_batch(*args)
    for env in range(nenv):
        _check(got, env, args)
    if nenv > 1:
        for foreign in (False, True):
            corrupt = tuple(field.copy() for field in got)
            for field in corrupt[1:]:
                lanes = field.reshape(-1, field.shape[2], 4)
                lanes[0, :, -1] = lanes[int(foreign), :, 0]
            with pytest.raises(AssertionError):
                _check(corrupt, 0, args)


@pytest.mark.simulator
def test_repeated_contour_vertex():
    from neuron_sim.contact.convex_ccd import convex_face_four as face
    from tests.support import kernel_contract_checks as _testing

    args = _batch(1, 5)
    for arg in args:
        arg[:, :, :, 1] = arg[:, :, :, 0]
    args[1][:, :, :, 4] = 0
    with _testing.simulator_only():
        valid, *selected = face.build(width=5).simulate_batch(*args)
    np.testing.assert_array_equal(valid[0, 0, 0], [1, 0, 1, 1])
    live = valid[0, 0, 0].astype(bool)
    for actual, source in zip(selected, args[2:], strict=True):
        np.testing.assert_array_equal(actual[0, 0][:, live], source[0, 0, :, :4][:, live])
