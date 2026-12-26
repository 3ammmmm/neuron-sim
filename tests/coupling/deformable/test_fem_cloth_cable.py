"""Run the same three-grid frames on NKI and on the compiled trn2 program.

Closed-form and dense virtual-work checks for the three-grid step.
"""

import re
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.coupling.deformable.fem_cloth_cable.reference import Binding, Joint, Mesh, Segments, fem_cloth_cable
from tests.support import compiled

CASES = [('overlap', 1), ('shared', 7), ('surface', 5), ('fixed', 9), ('transition', 1),
         ('disabled', 13), ('continuous', 4), ('tail', 129), ('disconnected', 3)]


def _frame(case, nenv):
    random = np.random.default_rng(148 + nenv)

    def values(*shape):
        return random.uniform(-.5, .5, (nenv, *shape)).astype(np.float32)

    def mesh(width, offset):
        mass = values(width) + 1
        mass[:, -1] = 0
        fixed = np.zeros_like(mass, bool)
        fixed[::2, 0] = True
        if case == 'fixed':
            fixed[1::2, 1:] = True
        return Mesh(values(width, 3) + offset, values(width, 3), mass, fixed, values(width, 3), values(width, 3))

    def binding(rows):
        weights = values(len(rows), len(rows[0])) + .75
        return Binding(np.asarray(rows), weights / weights.sum(-1, keepdims=True))

    def joint(left, right, axial):
        count = len(left)
        return Joint(binding(left), binding(right), values(count) + 1, values(count) + .5,
                     values(count) + .55 if axial else None)

    widths = (4, 4, 4) if case == 'overlap' else (6, 5, 4)
    fem, cloth, cable = (mesh(width, offset) for width, offset in zip(widths, (-.75, .25, 1.), strict=True))
    tets = [[0, 2, 1, 3], [3, 0, widths[0] - 1, 2]]
    triangles = [[1, 0, 2], [2, widths[1] - 1, 0]]
    if case == 'shared':
        tets[1] = [0, 0, 2, 1]
        triangles[1] = [1, 2, 1]
    edges = Segments([[0, 1], [1, 2], [3, 1]], [.125, .4, .25], values(3) + 1, .25)
    anchor = joint(tets, [[1], [1]], case != 'surface')
    seam = joint(triangles, [[0, 1], [1, 3]], case in ('surface', 'tail', 'disabled'))
    surface = joint(tets[::-1], triangles, case == 'continuous') if case in ('surface', 'continuous', 'tail') else None
    dt = (values(1) + 1) / 32
    valid = {}
    if case == 'disabled':
        valid = {name: values(width) > 0 for name, width in [('axial', 3), ('fem_cable', 2), ('cloth_cable', 2)]}
    if case == 'transition':
        position = np.zeros_like(cable.position)
        position[0, :, 0] = [0, .5, .5, 2]
        velocity = np.zeros_like(position)
        velocity[0, 1, 0] = 2
        cable = Mesh(position, velocity, [0, 1, 0, 0])
        edges = Segments([[0, 1], [1, 2], [1, 3]], [1, 2, 1], [4, 1, 1], 1)
        anchor = anchor._replace(stiffness=0, damping=0)
        seam = seam._replace(stiffness=0, damping=0)
        dt = .5
    if case == 'disconnected':
        def empty(width):
            return Binding(np.empty((0, width), int), np.empty((0, width), np.float32))
        anchor = Joint(empty(4), empty(1), 0)
        seam = Joint(empty(3), empty(2), 0)
        edges = Segments(np.empty((0, 2), int), 0, 0)
    return (fem, cloth, cable, edges, anchor, seam, dt), surface, valid


def _reference(args, surface, valid):
    links = list(args[3:6])
    for index, key in enumerate(('axial', 'fem_cable', 'cloth_cable')):
        if key in valid:
            joint = links[index]
            links[index] = joint._replace(stiffness=np.where(valid[key], joint.stiffness, 0),
                                          damping=np.where(valid[key], joint.damping, 0))
    return fem_cloth_cable(*args[:3], *links, args[6], fem_cloth=surface)


def _scales(expected, args, surface, valid):
    scales = {}
    loads = [np.zeros_like(mesh.position, dtype=np.float64) for mesh in args[:3]]
    axial = np.zeros_like(loads[2])
    for name, joint, grids in [('axial', args[3], (2, 2)), ('fem_cable', args[4], (0, 2)),
                               ('cloth_cable', args[5], (1, 2)), ('fem_cloth', surface, (0, 1))]:
        if joint is None:
            continue
        pair = getattr(expected, name)
        if pair.tension is not None:
            gap = pair.second.position - pair.first.position
            length = np.hypot.reduce(gap, axis=-1, keepdims=True)
            unit = np.divide(gap, length, out=np.zeros_like(gap), where=length > 0)
            rate = ((pair.second.velocity - pair.first.velocity) * unit).sum(-1)
            elastic = joint.stiffness * (length[..., 0] - joint.rest_length)
            viscous = joint.damping * rate
            scales[f'step.{name}.tension'] = np.where(valid.get(name, True), abs(elastic) + abs(viscous), 0)
        for side, grid in enumerate(grids):
            force = abs(pair[side].force.astype(np.float64))
            if name == 'axial':
                np.add.at(axial, (slice(None), np.asarray(joint.edges)[:, side]), force)
            else:
                nodes, weights = joint[side]
                np.add.at(loads[grid], (slice(None), nodes), weights[..., None] * force[:, :, None])
    for name, mesh, load in zip(('fem', 'cloth', 'cable'), args[:3], loads, strict=True):
        scales[f'step.{name}.exchange_force'] = load
        total = load + abs(mesh.internal_force) + abs(mesh.external_force)
        if name == 'cable':
            total += axial
        scales[f'step.{name}.total_force'] = scales[f'step.{name}.reaction'] = total
    return scales


def _compare(actual, expected, args, surface, valid):
    maxima = []
    scales = _scales(expected, args, surface, valid)

    def check(path, got, ref):
        if ref is None:
            assert got is None, path
        elif isinstance(ref, tuple):
            assert got._fields == ref._fields
            for key in ref._fields:
                check(f'{path}.{key}', getattr(got, key), getattr(ref, key))
        else:
            assert got.dtype == ref.dtype == np.float32 and got.shape == ref.shape, path
            assert np.isfinite(got).all() and np.isfinite(ref).all(), path
            error = abs(got.astype(np.float64) - ref)
            scale = scales.get(path, abs(ref.astype(np.float64)))
            bound = 16 * np.finfo(np.float32).eps * (1 + scale.astype(np.float64))
            ratio = error / bound
            maxima.append((ratio.max(initial=0), path, error.max(initial=0)))
            assert maxima[-1][0] <= 1, (path, maxima[-1], np.unravel_index(ratio.argmax(), ratio.shape))
            if path.endswith('.tension'):
                np.testing.assert_array_equal(got == 0, ref == 0)
                assert (got >= 0).all()

    check('step', actual, expected)
    for pair in actual[:4]:
        if pair is not None:
            np.testing.assert_array_equal(pair.second.force, -pair.first.force)
            if pair.tension is not None:
                np.testing.assert_array_equal(pair.first.force[pair.tension == 0], 0)
    for mesh, nodes in zip(args[:3], actual[-3:], strict=True):
        fixed = np.broadcast_to(mesh.fixed, mesh.position.shape[:2]) | (np.asarray(mesh.inv_mass) == 0)
        for key in ('position', 'velocity'):
            np.testing.assert_array_equal(getattr(nodes, key)[fixed].view(np.uint32),
                                          getattr(mesh, key)[fixed].view(np.uint32))
        np.testing.assert_array_equal(nodes.reaction[~fixed], 0)
        np.testing.assert_array_equal(nodes.reaction[fixed], -nodes.total_force[fixed])


def _compiled(leaf, data, folder):
    from neuronxcc.proto import ir_debug_info_pb2

    compiler = compiled.fresh()
    batches = []
    for index, inputs in enumerate(leaf.batches(data)):
        path = folder / str(index)
        path.mkdir(parents=True)
        neff, outputs = compiler.compile_trn2(leaf.function, *inputs, artifacts_dir=str(path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        counts = {file.stem.removeprefix('debug_info_asm_'):
                  len(ir_debug_info_pb2.ir_debug_info.FromString(file.read_bytes()).instructions)
                  for file in (path / 'sg00').glob('debug_info_asm_*.dbg')}
        assert counts['DVE'] > 0
        log = (path / 'log-neuron-cc.txt').read_text()
        re.search(r'(\d+) DGE instructions were scanned', log)[1]
        re.search(r'DMA Ring Spill\s*│\s*(\S+)', log)[1]
        batches.append(outputs)
    assert len(batches) == (data.nenv + 127) // 128
    fields = {}
    for key, parts in zip(leaf.writes, zip(*batches, strict=True), strict=True):
        assert all(part.shape == (128, 1, *getattr(data, key).shape[1:]) for part in parts)
        fields[key] = np.concatenate(parts)[:data.nenv, 0]
    return data.replace(**fields)


def _exercise(case, nenv, folder=None):
    from neuron_sim.coupling.deformable.fem_cloth_cable import kernel as device
    from neuron_sim.runtime import conv as _conv
    from tests.support.kernel_contract_checks import simulator_only

    args, surface, valid = _frame(case, nenv)
    model, data = device.prepare(*args, fem_cloth=surface, valid=valid)
    leaf = device.build(model)
    assert 0 < leaf.sbuf_peak <= _conv.CAPACITY
    for frame in range(2 if case in ('transition', 'continuous', 'disabled') else 1):
        expected = _reference(args, surface, valid)
        if folder is None:
            with simulator_only():
                result, info = _conv.run_segment(model, data, leaf.segment)
            assert info['executed'] == 'simulator'
        else:
            result = _compiled(leaf, data, folder / str(frame))
        actual = device.unpack(model, result)
        _compare(actual, expected, args, surface, valid)
        if case == 'transition':
            np.testing.assert_array_equal(actual.axial.tension, [[4 * frame, 0, 0]])
        for name, mask in valid.items():
            pair = getattr(actual, name)
            np.testing.assert_array_equal(pair.first.force[~mask], 0)
            np.testing.assert_array_equal(pair.second.force[~mask], 0)
        if frame == 0 and case in ('transition', 'continuous', 'disabled'):
            meshes = tuple(mesh._replace(position=nodes.position, velocity=nodes.velocity)
                           for mesh, nodes in zip(args[:3], actual[-3:], strict=True))
            args = (*meshes, *args[3:])
            valid = {name: ~mask for name, mask in valid.items()}
            if case == 'continuous':
                seam = args[5]
                moved = seam.second._replace(weights=seam.second.weights[..., ::-1])
                args = (*args[:5], seam._replace(second=moved), args[6])
            _, data = device.prepare(*args, fem_cloth=surface, valid=valid)
            assert device.build(model) is leaf


@pytest.mark.simulator
@pytest.mark.parametrize('case,nenv', CASES)
def test_nki(case, nenv):
    _exercise(case, nenv)


@pytest.mark.compiled
@pytest.mark.parametrize('case,nenv', CASES)
def test_trn2(case, nenv, tmp_path):
    _exercise(case, nenv, tmp_path)


@pytest.mark.simulator
@pytest.mark.parametrize('fault', ['mixed_grid', 'overwrite'])
def test_nki_detects_fault(monkeypatch, fault):
    from neuron_sim.coupling.deformable.fem_cloth_cable import kernel as device
    from neuron_sim.runtime import conv as _conv
    from tests.support.kernel_contract_checks import simulator_only

    args, surface, valid = _frame('overlap', 1)
    expected = _reference(args, surface, valid)
    if fault == 'mixed_grid':
        sample = device._sample

        def mixed(cx, state, nodes, weights, point):
            if state == cx.fields['fem']:
                nodes = nodes.copy()
                nodes[:, 0] = args[4].second.nodes[:, 0]
            sample(cx, state, nodes, weights, point)

        monkeypatch.setattr(device, '_sample', mixed)
    else:
        issue = _conv.Context.issue

        def overwrite(cx, op, dest, left, right=None):
            if op == 'add' and dest == left and dest.slot == cx.fields['cable_out'].slot and dest.shape == (1, 3):
                return issue(cx, 'copy', dest, right)
            return issue(cx, op, dest, left, right)

        monkeypatch.setattr(_conv.Context, 'issue', overwrite)
    with simulator_only():
        actual = device.fem_cloth_cable(*args, fem_cloth=surface, valid=valid)
    with pytest.raises(AssertionError, match='fem_cable.first.position' if fault == 'mixed_grid' else 'exchange_force'):
        _compare(actual, expected, args, surface, valid)


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def line(dtype, coordinates):
    position = np.zeros((1, len(coordinates), 3), dtype)
    position[0, :, 0] = coordinates
    return Mesh(position, np.zeros_like(position), 1)


def single(dtype):
    fem = line(dtype, [0, 4, 0, 0])
    cloth = line(dtype, [4, 4, 6])
    cable = line(dtype, [2, 4])
    cable.velocity[0, 1, 0] = 1
    anchor = Joint(Binding([[0, 1, 2, 3]], [.125, .25, .125, .5]), Binding([[0]], 1), 4, 0, .5)
    seam = Joint(Binding([[0, 1, 2]], [.25, .25, .5]), Binding([[0, 1]], [.25, .75]), 2)
    return fem, cloth, cable, Segments([[0, 1]], 1, 4, 2), anchor, seam


def test_single_cable(dtype):
    data = single(dtype)
    result = fem_cloth_cable(*data, .25)
    equal = np.testing.assert_array_equal
    equal(result.axial.tension, [[6]])
    equal(result.fem_cable.tension, [[2]])
    equal(result.fem_cable.first.position, [[[1, 0, 0]]])
    equal(result.cloth_cable.first.position, [[[5, 0, 0]]])
    equal(result.cloth_cable.second.position, [[[3.5, 0, 0]]])
    equal(result.cloth_cable.second.velocity, [[[.75, 0, 0]]])
    equal(result.cloth_cable.first.force, [[[-3, 0, 0]]])
    equal(result.cable.exchange_force, line(dtype, [-1.25, 2.25]).position)
    loads = ([.25, .5, .25, 1], [-.75, -.75, -1.5], [4.75, -3.75])
    for mesh, nodes, values in zip(data[:3], result[-3:], loads, strict=True):
        force = line(dtype, values).position
        speed = mesh.velocity + force / 4
        equal(nodes.total_force, force)
        equal(nodes.velocity, speed)
        equal(nodes.position, mesh.position + speed / 4)
        equal(nodes.reaction, 0)


def disconnected(dtype):
    def empty(width):
        return Binding(np.empty((0, width), int), np.empty((0, width), dtype))

    return Joint(empty(4), empty(1), 0), Joint(empty(3), empty(2), 0)


def test_slack_to_taut(dtype):
    fem, cloth, cable = line(dtype, [0]), line(dtype, [0]), line(dtype, [0, .5])
    cable.velocity[0, 1, 0] = 2
    cable = cable._replace(inv_mass=[0, 1])
    edges = Segments([[0, 1]], 1, 4, 1)
    first = fem_cloth_cable(fem, cloth, cable, edges, *disconnected(dtype), .5)
    np.testing.assert_array_equal(first.axial.tension, 0)
    np.testing.assert_array_equal(first.cable.total_force, 0)
    cable = cable._replace(position=first.cable.position, velocity=first.cable.velocity)
    second = fem_cloth_cable(fem, cloth, cable, edges, *disconnected(dtype), .5)
    np.testing.assert_array_equal(second.axial.tension, [[4]])
    np.testing.assert_array_equal(second.cable.reaction, [[[-4, 0, 0], [0, 0, 0]]])
    np.testing.assert_array_equal(second.cable.velocity, 0)
    np.testing.assert_array_equal(second.cable.position, cable.position)


@pytest.mark.parametrize('length,rate', [(0, 3), (1, 2), (1.5, -4)])
def test_no_compression(dtype, length, rate):
    mesh = line(dtype, [0, length])
    mesh.velocity[0, 1, 0] = rate
    with np.errstate(all='raise'):
        result = fem_cloth_cable(mesh, mesh, mesh, Segments([[0, 1]], 1, 2, 1), *disconnected(dtype), 0)
    np.testing.assert_array_equal(result.axial.tension, 0)
    np.testing.assert_array_equal(result.cable.total_force, 0)
    np.testing.assert_array_equal(result.cable.position, mesh.position)
    np.testing.assert_array_equal(result.cable.velocity, mesh.velocity)


def test_empty_connections(dtype):
    mesh = line(dtype, [0, 2])._replace(internal_force=[1, 0, 0], external_force=[0, -2, 0], fixed=[False, True])
    result = fem_cloth_cable(mesh, mesh, mesh, Segments(np.empty((0, 2), int), 0, 0), *disconnected(dtype), .5)
    assert result.axial.tension.shape == (1, 0)
    for nodes in result[-3:]:
        np.testing.assert_array_equal(nodes.exchange_force, 0)
        np.testing.assert_array_equal(nodes.position, [[[.25, -.5, 0], [2, 0, 0]]])
        np.testing.assert_array_equal(nodes.velocity, [[[.5, -1, 0], [0, 0, 0]]])
        np.testing.assert_array_equal(nodes.reaction, [[[0, 0, 0], [-1, 2, 0]]])


def matrix(mesh, binding):
    count = mesh.position.shape[1]
    rows = np.eye(count)[binding.nodes]
    return np.einsum('lk,lkn->ln', np.asarray(binding.weights, np.float64), rows)


def check_step(meshes, edges, anchor, seam, surface, dt, result):
    dtype = meshes[0].position.dtype
    ratios = []

    def check(actual, reference, scale=None):
        assert actual.dtype == dtype and actual.shape == reference.shape
        bound = 16 * np.finfo(dtype).eps * (1 + (abs(reference) if scale is None else scale))
        ratio = abs(actual.astype(np.float64) - reference) / bound
        ratios.append(ratio.max())
        assert ratio.max() <= 1, (np.unravel_index(ratio.argmax(), ratio.shape), ratio.max())

    positions = [mesh.position.astype(np.float64) for mesh in meshes]
    velocities = [mesh.velocity.astype(np.float64) for mesh in meshes]
    loads = [np.zeros_like(position) for position in positions]
    scales = [np.zeros_like(position) for position in positions]
    moment = np.zeros((len(dt), 3))
    for left, right, joint, pair in [(0, 2, anchor, result.fem_cable), (1, 2, seam, result.cloth_cable),
                                     (0, 1, surface, result.fem_cloth)]:
        first = matrix(meshes[left], joint.first)
        second = matrix(meshes[right], joint.second)
        start, end = first @ positions[left], second @ positions[right]
        slow, fast = first @ velocities[left], second @ velocities[right]
        check(pair.first.position, start)
        check(pair.second.position, end)
        check(pair.first.velocity, slow)
        check(pair.second.velocity, fast)
        delta, speed = end - start, fast - slow
        if joint.rest_length is None:
            assert pair.tension is None
            force = joint.stiffness * delta + joint.damping * speed
        else:
            distance = np.linalg.norm(delta, axis=-1)
            elastic = joint.stiffness * (distance - joint.rest_length)
            viscous = joint.damping * np.einsum('...i,...i->...', delta, speed) / distance
            pull = np.maximum(0, elastic + viscous)
            pull[distance <= joint.rest_length] = 0
            check(pair.tension, pull, abs(elastic) + abs(viscous))
            force = delta * (pull / distance)[..., None]
        check(pair.first.force, force)
        np.testing.assert_array_equal(pair.second.force, -pair.first.force)
        moment += np.cross(start - end, force).sum(1)
        loads[left] += first.T @ force
        loads[right] -= second.T @ force
        scales[left] += first.T @ abs(force)
        scales[right] += second.T @ abs(force)

    for nodes, load, scale in zip(result[-3:], loads, scales, strict=True):
        check(nodes.exchange_force, load, scale)

    incidence = np.eye(positions[2].shape[1])[edges.edges]
    for index, point in enumerate((result.axial.first, result.axial.second)):
        check(point.position, incidence[:, index] @ positions[2])
        check(point.velocity, incidence[:, index] @ velocities[2])
    difference = incidence[:, 1] - incidence[:, 0]
    vector = difference @ positions[2]
    distance = np.linalg.norm(vector, axis=2)
    unit = vector / distance[..., None]
    elastic = edges.stiffness * (distance - edges.rest_length)
    viscous = edges.damping * np.sum(unit * (difference @ velocities[2]), axis=2)
    tension = np.where(distance > edges.rest_length, np.clip(elastic + viscous, 0, None), 0)
    check(result.axial.tension, tension, abs(elastic) + abs(viscous))
    pull = unit * tension[..., None]
    check(result.axial.first.force, pull)
    np.testing.assert_array_equal(result.axial.second.force, -result.axial.first.force)
    loads[2] -= difference.T @ pull
    scales[2] += abs(difference.T) @ abs(pull)

    measured = []
    for index, (mesh, nodes) in enumerate(zip(meshes, result[-3:], strict=True)):
        internal, external = mesh.internal_force.astype(float), mesh.external_force.astype(float)
        total = loads[index] + internal + external
        scale = scales[index] + abs(internal) + abs(external)
        check(nodes.total_force, total, scale)
        measured.append(nodes.total_force.astype(float) - internal - external)
        fixed = mesh.fixed | (mesh.inv_mass == 0)
        check(nodes.reaction, np.where(fixed[..., None], -total, 0), scale)
        np.testing.assert_array_equal(nodes.reaction[~fixed], 0)
        np.testing.assert_array_equal(nodes.reaction[fixed], -nodes.total_force[fixed])
        speed = velocities[index] + (dt.astype(float) * mesh.inv_mass)[..., None] * total
        position = positions[index] + dt[..., None] * speed
        check(nodes.velocity[~fixed], speed[~fixed])
        check(nodes.position[~fixed], position[~fixed])
        for value, original in [(nodes.position, mesh.position), (nodes.velocity, mesh.velocity)]:
            assert value[fixed].tobytes() == original[fixed].tobytes()

    load = np.concatenate(measured, axis=1)
    points = np.concatenate(positions, axis=1)
    scale = np.concatenate(scales, axis=1)
    check(load.sum(1).astype(dtype), np.zeros_like(moment), scale.sum(1))
    torque = np.cross(points, load).sum(1)
    terms = np.cross(points, np.concatenate(loads, axis=1))
    check(torque.astype(dtype), moment, abs(terms).sum(1))
    return max(ratios)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_shared_two_steps(dtype, nenv):
    rng = np.random.default_rng(4801)

    def mesh(count):
        def field(scale):
            return rng.uniform(-scale, scale, (nenv, count, 3)).astype(dtype)

        inv_mass = rng.uniform(.2, 1.2, (nenv, count)).astype(dtype)
        inv_mass[:, -1] = 0
        fixed = np.zeros_like(inv_mass, bool)
        fixed[::2, 1] = True
        return Mesh(field(.7), field(.2), inv_mass, fixed, field(.1), field(.15))

    meshes = [mesh(8), mesh(6), mesh(5)]
    tet = Binding([[7, 3, 1, 2], [4, 3, 6, 1]], [[.125, .25, .125, .5], [.25, .125, .5, .125]])
    triangle = Binding([[5, 0, 2], [1, 2, 5]], [[.125, .375, .5], [.25, .625, .125]])
    anchor = Joint(tet, Binding([[1], [1]], [[1], [1]]), .75, .125, .25)
    seam = Joint(triangle, Binding([[3, 1], [1, 4]], [[.75, .25], [.625, .375]]), .5, .25)
    surface = Joint(tet, triangle, .375, .125)
    edges = Segments(np.array([[3, 1], [1, 0], [1, 4], [2, 3]]), [.25, .5, .75, .375], .75, .125)
    dt = rng.uniform(.01, .05, (nenv, 1)).astype(dtype)
    for _frame in range(2):
        for mesh_input in meshes:
            mesh_input.position.flags.writeable = mesh_input.velocity.flags.writeable = False
        result = fem_cloth_cable(*meshes, edges, anchor, seam, dt, fem_cloth=surface)
        check_step(meshes, edges, anchor, seam, surface, dt, result)
        meshes = [state._replace(position=nodes.position, velocity=nodes.velocity, external_force=-state.external_force)
                  for state, nodes in zip(meshes, result[-3:], strict=True)]


def test_wrong_grid_index(dtype):
    fem, cloth, cable, edges, anchor, seam = single(dtype)
    bad = seam._replace(second=Binding([[0, 2]], [.5, .5]))
    with pytest.raises(IndexError):
        fem_cloth_cable(fem, cloth, cable, edges, anchor, bad, .1)


def test_wrong_load_shape(dtype):
    fem, cloth, cable, edges, anchor, seam = single(dtype)
    with pytest.raises(ValueError):
        fem_cloth_cable(fem._replace(internal_force=np.ones((2, 4, 3))), cloth, cable, edges, anchor, seam, .1)
