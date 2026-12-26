"""Freeze local heightfield rays and replay the two output ports of the ray kernel."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest

from tests.support import compiled
from neuron_sim.runtime.layout_render import RAY_MISS_T
from neuron_sim.types import Model, Option
from tests.primitives.test_ray_extra import check, pack


def model(heights, size):
    rows, cols = heights.shape
    return Model(Option(), {'nhfield': 1}, {
        'hfield_nrow': np.array([rows]), 'hfield_ncol': np.array([cols]), 'hfield_adr': np.array([0]),
        'hfield_size': size[None], 'hfield_data': heights.ravel()}, {}, np.float32)


def freeze(path, nenv):
    import mujoco

    from neuron_sim.primitives.ray_extra.reference import ray_hfield
    from tests.primitives.test_ray_extra_reference import check as check_c
    from tests.primitives.test_ray_extra_reference import hfield_reference

    heights = np.array([[.1, .25, .82, .2, .1], [.12, .22, .82, .24, .13], [.1, .24, .82, .2, .1]], 'f')
    size = np.array([2., 1.5, 1.17, .4], 'f')
    index = np.arange(nenv)
    pair = index // 2
    sign = np.where(pair % 2, -1, 1)
    point = np.column_stack((-1.75 * sign, -.83 + .23 * (pair % 9),
                             size[2] * heights.max() + np.where(index % 2, .025, -.025))).astype('f')
    direction = np.zeros_like(point)
    direction[:, 0] = sign * (.87 + .03 * (pair % 11))
    distance = ray_hfield(model(heights, size), 0, size, point, direction)
    rows, cols = heights.shape
    extents = ' '.join(str(float(value)) for value in size)
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco><asset><hfield name="ridge" nrow="{rows}" ncol="{cols}"
        size="{extents}"/></asset><worldbody><geom type="hfield" hfield="ridge"/></worldbody></mujoco>''')
    mjm.hfield_data[:] = heights.ravel()
    mjd = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, mjd)
    c_distance = hfield_reference(mjm, mjd, point, direction)
    check_c(distance, c_distance, np.float32)
    np.savez(path, heights=heights, size=size, point=point, direction=direction, hit=np.isfinite(distance),
             distance=distance, c_distance=c_distance)


def probe(terrain, group):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.primitives.ray_extra import kernel as _ray_extra

    context = _conv.Context(group)
    point, direction = context.temp(3, 1), context.temp(3, 1)
    hit, distance = _ray_extra.emit_ray_hfield_hit(context, point, direction, _ray_extra.build(terrain))
    shapes, ops = tuple(context.shapes), tuple(context.ops)
    inputs, outputs = (point.slot, direction.slot), (hit.slot, distance.slot)

    @nki.jit
    def kernel(origins, vectors):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        nisa.dma_copy(dst=slots[inputs[0]], src=origins)
        nisa.dma_copy(dst=slots[inputs[1]], src=vectors)
        _ray_extra.execute_ops(slots, ops)
        results = []
        for slot in outputs:
            result = nl.ndarray(shapes[slot], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[slot])
            results.append(result)
        return tuple(results)

    return kernel, context


def replay(path, backend):
    import nki

    from tests.support import kernel_contract_checks as _testing

    with np.load(path, allow_pickle=False) as packet:
        point, direction = packet['point'], packet['direction']
        count = len(point)
        group = (count + 127) // 128
        indices = np.arange(128 * group) % count
        ports = pack(point[indices], direction[indices])
        kernel, context = probe(model(packet['heights'], packet['size']), group)
        if backend == 'nki':
            with _testing.simulator_only():
                outputs = nki.simulate(kernel)(*ports)
        elif backend == 'compiled':
            compiler = compiled.namespace()
            with TemporaryDirectory() as folder:
                neff, outputs = compiler['compile_trn2'](kernel, *ports, artifacts_dir=folder, simulate_compiled=True)
                assert Path(neff).stat().st_size > 0
        else:
            raise ValueError(backend)
        valid, actual = outputs
        assert valid.shape == actual.shape == (128, group, 1, 1)
        assert valid.dtype == actual.dtype == np.float32
        valid, actual = valid.ravel()[:count], actual.ravel()[:count]
        np.testing.assert_array_equal(valid, packet['hit'], err_msg='hit bit mismatch')
        np.testing.assert_array_equal(actual[valid == 0], RAY_MISS_T)
        for field in ('distance', 'c_distance'):
            check(actual, packet[field].astype('f'))


@pytest.fixture(scope='module', params=[1, 7, 129])
def frozen(tmp_path_factory, request):
    path = tmp_path_factory.mktemp('terrain') / 'rays.npz'
    freeze(path, request.param)
    return path


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('backend', ['nki', 'compiled'])
def test_replay(frozen, backend):
    replay(frozen, backend)


def test_crosses_cell(tmp_path):
    path = tmp_path / 'rays.npz'
    freeze(path, 7)
    with np.load(path, allow_pickle=False) as packet:
        hit, point, direction = packet['hit'], packet['point'], packet['direction']
        np.testing.assert_array_equal(hit, np.arange(len(hit)) % 2 == 0)
        np.testing.assert_array_equal(point[1::2, :2], point[:-1:2, :2])
        np.testing.assert_array_equal(direction[1::2], direction[:-1:2])
        extent = packet['size'][0]
        spacing = 2 * extent / (packet['heights'].shape[1] - 1)
        impact = point[hit, 0] + direction[hit, 0] * packet['distance'][hit]
        start_cell = np.floor((point[hit, 0] + extent) / spacing)
        hit_cell = np.floor((impact + extent) / spacing)
        np.testing.assert_array_equal(hit_cell - start_cell, np.sign(direction[hit, 0]))


@pytest.mark.simulator
def test_start_cell_only_rejected(tmp_path, monkeypatch):
    from neuron_sim.primitives.ray_extra import kernel as _ray_extra

    path = tmp_path / 'rays.npz'
    freeze(path, 7)
    with np.load(path, allow_pickle=False) as packet:
        steps = sum(packet['heights'].shape)
    monkeypatch.setattr(_ray_extra, 'range', lambda *args: range(1) if args == (steps,) else range(*args),
                        raising=False)
    with pytest.raises(AssertionError, match='hit bit mismatch'):
        replay(path, 'nki')


@pytest.mark.simulator
def test_changed_ridge_rejected(tmp_path):
    path = tmp_path / 'rays.npz'
    freeze(path, 7)
    with np.load(path, allow_pickle=False) as packet:
        changed = dict(packet)
    changed['heights'][:, 2] = .25
    np.savez(path, **changed)
    with pytest.raises(AssertionError, match='hit bit mismatch'):
        replay(path, 'nki')
