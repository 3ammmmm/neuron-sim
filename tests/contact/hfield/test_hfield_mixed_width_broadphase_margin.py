"""Check mixed prism intervals against independent world bounds and same-pose C contacts."""

from dataclasses import replace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, make_contact_layout
from neuron_sim.contact.core.broadphase import static as static_broadphase
from neuron_sim.contact.core import contact_params
from neuron_sim.contact.hfield.hfield_sphere_slot_ranges import hfield_sphere_slot_ranges
from neuron_sim.contact.core.mesh import make_convex
from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.contact.core.broadphase import reference as broadphase
from neuron_sim.contact.hfield.hfield_sphere_pair.reference import hfield_sphere_pair
from neuron_sim.contact.narrowphase.narrowphase_sphere_sphere.reference import _sphere_sphere


def _scene(dtype, reverse, monkeypatch):
    names = ('large', 'small') if reverse else ('small', 'large')
    bodies = ''.join(f'<body><freejoint/><geom name="{name}_ball" size=".125"/></body>' for name in names)
    settings = {'small': (.015625, .03125), 'large': (.0625, .078125)}
    pairs = ''.join(f'<pair geom1="{name}" geom2="{name}_ball" margin="{settings[name][0]}" '
                    f'gap="{settings[name][1]}"/>' for name in names)
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco><asset>
      <hfield name="small" size="1 1 1 .25" nrow="2" ncol="2"/>
      <hfield name="large" size="1.5 1 1 .25" nrow="3" ncol="4"/></asset>
      <default><geom contype="0" conaffinity="0"/></default><worldbody>
      <geom name="small" type="hfield" hfield="small"/>
      <geom name="large" type="hfield" hfield="large"/>
      <geom name="fixed" size=".25"/>{bodies}
      <body><freejoint/><geom name="moving" size=".125"/></body></worldbody>
      <contact>{pairs}<pair geom1="fixed" geom2="moving" margin=".025" gap=".055"/></contact></mujoco>''')
    for values in (mjm.geom_size, mjm.geom_rbound, mjm.geom_aabb, mjm.hfield_size, mjm.pair_margin, mjm.pair_gap):
        values[:] = values.astype(dtype)
    model = loader.put_model(mjm).cast(dtype)
    fields = make_convex(model).hfields
    base = make_contact_layout(model)
    ordinary, terrain = base.families
    assert [mjm.geom(int(first)).name for first in base.pair_geom[:, 0]] == ['fixed', *names]
    assets = model.geom_dataid[base.pair_geom[terrain.pairs, 0]]
    ranges, stop = hfield_sphere_slot_ranges(fields, assets, ordinary.slots.stop)
    slots = (range(1), *ranges)
    widths = list(map(len, slots))
    assert widths == ([1, 12, 2] if reverse else [1, 2, 12])
    candidates = {key: ((pair, slots[pair].start, widths[pair]),)
                  for key, ((pair, _, _),) in reversed(base.candidates.items())}
    layout = replace(base, candidates=candidates, ncand=stop, contact_dim=np.repeat(base.pair_dim, widths),
                     families=(ordinary, replace(terrain, slots=slice(1, stop))))
    for consumer in (static_broadphase, contact_params):
        monkeypatch.setattr(consumer, 'make_contact_layout', lambda _: layout)
    return mjm, model, fields, layout, slots


def _poses(model, layout, rotation, gaps):
    centers = np.zeros((len(gaps), model.ngeom, 3))
    for pair, (first, second) in enumerate(layout.pair_geom):
        centers[:, first, 0] = (pair - 1) * 4
        centers[:, second] = centers[:, first]
        if pair:
            half_width = model.hfield_size[model.geom_dataid[first], 0]
            centers[:, second, 0] += half_width + model.geom_size[second, 0] + gaps[:, pair]
            centers[:, second, 1:] = [-.55, -.1]
            centers[-1, second] = centers[-1, first] + [0., 0., .6]
        else:
            distance = model.geom_size[first, 0] + model.geom_size[second, 0] + gaps[:, pair]
            centers[:, second, :2] += distance[:, None] * [.6, .8]
    xmat = np.broadcast_to(rotation, (*centers.shape[:2], 3, 3))
    return (centers @ rotation.T).astype(model.dtype), xmat.astype(model.dtype)


def _bounds(model, pairs, xpos, xmat, detection):
    def project(matrix, vector):
        return (matrix[..., 0] * vector[:, 0, None] + matrix[..., 1] * vector[:, 1, None]
                + matrix[..., 2] * vector[:, 2, None])

    center = xpos + project(xmat, model.geom_aabb[:, :3])
    extent = project(abs(xmat), model.geom_aabb[:, 3:])
    hits = []
    for (first, second), limit in zip(pairs, detection, strict=True):
        overlap = abs(center[:, second] - center[:, first]) <= extent[:, first] + extent[:, second] + limit
        hit = overlap.all(axis=1)
        if model.geom_type[first] != mujoco.mjtGeom.mjGEOM_HFIELD:
            radius = model.geom_rbound[first] + model.geom_rbound[second] + limit
            hit &= np.linalg.norm(xpos[:, second] - xpos[:, first], axis=1) <= radius
        hits.append(hit)
    return np.stack(hits, axis=1)


def _contacts(mjm, model, fields, layout, slots, xpos, xmat, hit, detection, params):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    shape = (len(xpos), layout.ncand)
    dist = np.full(shape, CONTACT_INACTIVE_DIST, model.dtype)
    pos = np.zeros((*shape, 3), model.dtype)
    frame = np.zeros((*shape, 3, 3), model.dtype)
    first, second = layout.pair_geom[0]
    dist[:, 0], pos[:, 0], normal = _sphere_sphere(xpos[:, first], model.geom_size[first, 0],
                                                 xpos[:, second], model.geom_size[second, 0])
    frame[:, 0] = _math.make_frame(normal)
    valid = [dist[:, 0] < detection[0]]
    for pair, (terrain, ball) in enumerate(layout.pair_geom[1:], 1):
        records = hfield_sphere_pair(fields[model.geom_dataid[terrain]], xpos[:, terrain], xmat[:, terrain],
                                     xpos[:, ball], model.geom_size[ball, 0], detection[pair])
        valid.append(records.valid.any(axis=1))
        block = slots[pair]
        dist[:, block] = np.where(records.valid, records.dist, model.dtype.type(CONTACT_INACTIVE_DIST))
        pos[:, block], frame[:, block] = records.pos, records.frame
    needed = np.stack(valid, axis=1)
    assert not (needed & ~hit).any()
    assert hit[-1, 1:].all() and not needed[-1, 1:].any()
    refs, replay = [], []
    active = np.zeros_like(hit)
    state = mujoco.MjData(mjm)
    mujoco.mj_kinematics(mjm, state)
    for env, centers in enumerate(xpos):
        state.geom_xpos[:] = centers
        state.geom_xmat[:] = xmat[env].reshape(-1, 9)
        mujoco.mj_collision(mjm, state)
        source = mjref.contacts(mjm, state)
        refs.append(source)
        if model.dtype == np.float32:
            replay.append(metrics.replay32_source(mjm, centers, xmat[env], source))
        for pair, geoms in enumerate(layout.pair_geom):
            rows = np.all(source['geom'] == geoms, axis=1)
            active[env, pair] = source['active'][rows].any()
            count = rows.sum()
            assert not count or hit[env, pair]
            assert count == (dist[env, slots[pair]] < detection[pair]).sum()
    assert active.any(axis=0).all()
    assert (needed & ~active).any(axis=0).all()
    assert (~needed).any(axis=0).all()
    got = dict(contact_dist=dist, contact_pos=pos, contact_frame=frame,
               contact_geom=np.broadcast_to(params.geom, (*shape, 2)),
               contact_includemargin=np.broadcast_to(params.includemargin, shape))
    match = metrics.match_contacts(mjm, refs, got, 'contact_assemble', metrics.Tolerances.load(),
                                   model.dtype.name, model.dtype, pointwise=True, replay=replay or None)
    errors = [result.line() for result in match.results if not result.ok]
    assert not errors, errors


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('sample', range(11))
def test_mixed_width_margin(dtype, reverse, sample, monkeypatch):
    mjm, model, fields, layout, slots = _scene(dtype, reverse, monkeypatch)
    rotation = np.eye(3)
    if sample:
        quat = np.random.default_rng(20261213).normal(size=(10, 4))[sample - 1]
        mujoco.mju_quat2Mat(rotation.ravel(), quat / np.linalg.norm(quat))
    scan = np.r_[np.arange(-4, 21) * .012, np.linspace(.3, 3., 10), 6., -.05]
    gaps = np.full((3, len(scan), 3), -.05)
    for pair in range(3):
        gaps[pair, :, pair] = scan
    gaps[0, :, 1:] = 6.
    xpos, xmat = _poses(model, layout, rotation, np.vstack((gaps.reshape(-1, 3), [6., 0., 0.])))
    data = loader.make_data(model, len(xpos), dtype).replace(geom_xpos=xpos, geom_xmat=xmat)
    result = broadphase.run(model, data)
    params = contact_params.make_contact_params(model)
    starts = [block.start for block in slots]
    np.testing.assert_array_equal(params.includemargin[starts], mjm.pair_margin[layout.pair_id])
    np.testing.assert_array_equal(params.gap[starts], mjm.pair_gap[layout.pair_id])
    limits = params.includemargin + params.gap
    detection = limits[starts]
    expected = _bounds(model, layout.pair_geom, xpos, xmat, detection)
    np.testing.assert_array_equal(result.pair_hit, expected)
    np.testing.assert_array_equal(result.broadphase_geom, np.where(expected[..., None], layout.pair_geom, -1))
    previous = loader.make_data(model, 1, dtype)
    for pair, sweep in enumerate(expected[:-1].reshape(gaps.shape)):
        np.testing.assert_array_equal(sweep[[0, -2, -1], pair], [True, False, True])
        assert np.all(np.delete(sweep, pair, axis=1) == (pair != 0))
        for index in (0, len(scan) - 2, len(scan) - 1):
            env = pair * len(scan) + index
            previous = broadphase.run(model, previous.replace(geom_xpos=xpos[[env]], geom_xmat=xmat[[env]]))
            np.testing.assert_array_equal(previous.pair_hit[0], sweep[index])
            np.testing.assert_array_equal(previous.broadphase_geom[0], result.broadphase_geom[env])
    if not sample:
        wrong = _bounds(model, layout.pair_geom, xpos, xmat, limits[:layout.npair])
        assert np.any(wrong[:, 2] != expected[:, 2])
    _contacts(mjm, model, fields, layout, slots, xpos, xmat, result.pair_hit, detection, params)
