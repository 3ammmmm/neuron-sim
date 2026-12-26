"""Convex SAT witnesses and native multicontact, checked against default MuJoCo."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.convex_ccd.narrowphase_convex_convex.static import STAGES
from neuron_sim.contact.convex_ccd.narrowphase_convex_convex import reference as segment
from tests.contact.convex_ccd.test_split_face import _scene


@pytest.mark.parametrize('position', [
    pytest.param((-.3625247119472968, .020101223219984827, -.5244608720696116), id='gap-001'),
    pytest.param((-.36462763687014144, .02010122244029194, -.527863475009844), id='gap-005'),
])
def test_margin_simplex_stop(position):
    mjm, state = _scene()
    mjm.geom_margin[:] = .01
    state.qpos[:3] = position
    state.qpos[3:] = (8.148062264778517e-17, .44590375574251706, .8516005006370485, -.27558379475115374)
    model, data, (ref,) = _inputs(mjm, [state], np.float64)
    result = segment.run(model, data)
    assert ref.ncon == result.ncon.item() == 4
    assert np.all((ref.contact.dist > 0) & (ref.contact.dist < ref.contact.includemargin))
    fields = ('geom', 'dist', 'pos', 'frame', 'includemargin', 'dim', 'friction', 'solref', 'solreffriction', 'solimp')
    expected = {'contact_' + name: getattr(ref.contact, name) for name in fields}
    actual = {name: getattr(result, name)[0].reshape(value.shape) for name, value in expected.items()}
    testing.assert_fields(actual, expected, 'narrowphase_mesh_mesh', 'convex', np.float64)


def _inputs(mjm, sources, dtype):
    poses = testing.staged(mjm, sources, *STAGES)
    model = loader.put_model(mjm)
    data = loader.make_data(model, len(poses), dtype).replace(
        geom_xpos=np.stack([pose.geom_xpos for pose in poses]).astype(dtype),
        geom_xmat=np.stack([pose.geom_xmat.reshape(-1, 3, 3) for pose in poses]).astype(dtype))
    return model, data, testing.staged(mjm, poses, 'mj_collision')


@pytest.mark.parametrize('first,env,pair', [(0, 0, (3, 2)), (1000, 0, (1, 2)),
                                            (1000, 1, (3, 2)), (6, 0, (3, 2))],
                         ids=['box-depth', 'mesh-depth', 'edge-replacement', 'retained-single'])
def test_replay(monkeypatch, first, env, pair):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref
    from tests.support.mujoco_reference.runner import contact_state

    mjm = testing.model('convex')
    sources = [contact_state('convex/convex.xml', mjm, 0, first + idx, 'convex_convex')
               for idx in range(1 if first == 6 else 4)]
    model, data, refs = _inputs(mjm, sources, np.float64)
    result = segment.run(model, data)
    ref = refs[env].contact
    picked = (ref.geom == pair).all(-1)
    active = (result.contact_geom[env] == pair).all(-1) & (result.contact_cand[env] >= 0)
    assert picked.any() and active.any()
    if first == 6:
        assert active.sum() == picked.sum() == 1
    if env == 1:
        assert picked.sum() == 2 and active.sum() <= 2
    key = 'narrowphase_box_mesh' if pair[0] == 3 else 'narrowphase_mesh_mesh'
    testing.assert_fields({'contact_dist': result.contact_dist[env, active].min()},
                          {'contact_dist': ref.dist[picked].min()}, key, 'convex')
    report = metrics.match_contacts(mjm, [mjref.contacts(mjm, ref_data) for ref_data in refs],
                                    loader.get_data(model, result), segment.BINDING.segment,
                                    metrics.Tolerances.load().for_model('convex'), 'float64', 'float64',
                                    family='convex_convex')
    assert all(item.ok for item in report.results), [item for item in report.results if not item.ok]


def _boxes(mesh=True, margin=0, extra_geoms=''):
    asset = ('<asset><mesh name="cube" vertex="-1 -1 -1  -1 -1 1  -1 1 -1  -1 1 1'
             '  1 -1 -1  1 -1 1  1 1 -1  1 1 1"/></asset>')
    shape = 'type="mesh" mesh="cube"' if mesh else 'type="box" size="1 1 1"'
    return mujoco.MjModel.from_xml_string(f'''<mujoco>{asset}<worldbody>
      <geom type="plane" size="1 1 1" pos="0 0 -5"/><geom {shape} margin="{margin}"/>
      {extra_geoms}<body><freejoint/><geom type="box" size="1 1 1"/></body></worldbody></mujoco>''')


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_face_and_separation(dtype):
    mjm = _boxes()
    heights = np.array([1.75, 2.125, 1.5, 4.])
    sources = [mujoco.MjData(mjm) for _ in heights]
    for state, height in zip(sources, heights, strict=True):
        state.qpos[:3] = [.25, 0, height]
    model, data, refs = _inputs(mjm, sources, dtype)
    family = next(fam for fam in make_contact_layout(model).families if fam.name == 'convex_convex')
    with np.errstate(over='raise', invalid='raise'):
        result = segment.run(model, data)
    np.testing.assert_array_equal(result.ncon, [ref.ncon for ref in refs])
    np.testing.assert_array_equal(result.ncon, [4, 0, 4, 0])
    for env in (0, 2):
        mask = result.contact_cand[env] >= 0
        testing.assert_fields({'contact_dist': result.contact_dist[env, mask]},
                              {'contact_dist': refs[env].contact.dist}, 'narrowphase_box_mesh', dtype=dtype)
    for env in (1, 3):
        assert result.cand_dist[env, family.slots.start] == dtype(heights[env] - 2)
    assert result.cand_frame.dtype == result.cand_pos.dtype == dtype


def test_margin_and_slot_isolation():
    mjm = _boxes(margin=1.5)
    state = mujoco.MjData(mjm)
    state.qpos[:3] = [0, 0, 2.25]
    model, data, _ = _inputs(mjm, [state], np.float32)
    family = next(fam for fam in make_contact_layout(model).families if fam.name == 'convex_convex')
    other = np.ones(data.cand_dist.shape[1], bool)
    other[family.slots] = False
    assert other.any()
    disabled = data.replace(pair_hit=np.zeros_like(data.pair_hit))
    originals = [getattr(data, field).copy() for field in ('cand_dist', 'cand_pos', 'cand_frame')]
    candidates = segment.candidates(model, disabled)
    for field, original in zip(('cand_dist', 'cand_pos', 'cand_frame'), originals, strict=True):
        np.testing.assert_array_equal(getattr(candidates, field)[:, other], original[:, other])
        np.testing.assert_array_equal(getattr(data, field), original)
    assert (candidates.cand_dist[:, family.slots] == .25).any()
    assert segment.run(model, disabled).ncon.item() == 0
    state.qpos[2] = 3.5
    model, data, _ = _inputs(mjm, [state], np.float32)
    assert segment.run(model, data).ncon.item() == 0


def test_box_box_is_not_this_family():
    model = loader.put_model(_boxes(mesh=False))
    data = loader.make_data(model, 1)
    assert 'box_box' in {fam.name for fam in make_contact_layout(model).families}
    assert segment.candidates(model, data) is segment.run(model, data) is data


def test_cross_batch_independence():
    mjm = testing.model('convex')
    state = mujoco.MjData(mjm)
    mujoco.mj_kinematics(mjm, state)
    model = loader.put_model(mjm)

    def batch(size):
        return loader.put_data(mjm, [state] * size, model, np.float32)

    data = batch(129)
    baseline = segment.run(model, data)
    xpos = data.geom_xpos.copy()
    xpos[128, 3] = xpos[128, 2]
    mixed = segment.run(model, data.replace(geom_xpos=xpos))
    head = segment.run(model, batch(128))
    tail = segment.run(model, batch(1).replace(geom_xpos=xpos[128:]))
    assert np.any((baseline.cand_dist[128] > 0) & (mixed.cand_dist[128] < 0))
    for field in ('cand_dist', 'cand_pos', 'cand_frame'):
        before, after = getattr(baseline, field), getattr(mixed, field)
        np.testing.assert_array_equal(after[0, 30], before[0, 30], err_msg=field)
        np.testing.assert_array_equal(after[:128], before[:128], err_msg=field)
        joined = np.concatenate((getattr(head, field), getattr(tail, field)))
        np.testing.assert_array_equal(after, joined, err_msg=field)


def test_mixed_pair_witnesses(monkeypatch):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    mjm = _boxes(extra_geoms='<geom type="mesh" mesh="cube" pos="4 0 0"/>'
                             '<geom type="mesh" mesh="cube" pos="0 6 0"/>')
    state = mujoco.MjData(mjm)
    state.qpos[:3] = [.25, 0, 1.75]
    model, data, refs = _inputs(mjm, [state], np.float64)
    result = segment.run(model, data)
    assert refs[0].ncon == result.ncon.item() == 4
    report = metrics.match_contacts(mjm, [mjref.contacts(mjm, refs[0])], loader.get_data(model, result),
                                    segment.BINDING.segment, metrics.Tolerances.load().for_model('convex'),
                                    'float64', 'float64', family='convex_convex')
    assert all(item.ok for item in report.results), [item for item in report.results if not item.ok]

    xpos = data.geom_xpos.copy()
    xpos[0, 1, 2] -= 10
    separated = segment.run(model, data.replace(geom_xpos=xpos))
    layout = make_contact_layout(model)
    family = next(fam for fam in layout.families if fam.name == 'convex_convex')
    for index, (box, mesh) in enumerate(layout.pair_geom[family.pairs]):
        if mesh == 1:
            continue
        start = family.slots.start + 4 * index
        slots = slice(start, start + 4)
        gap = np.abs(xpos[0, box] - xpos[0, mesh]).max() - 2
        np.testing.assert_array_equal(result.cand_dist[0, slots], [gap, 1, 1, 1])
        for field in ('cand_pos', 'cand_frame'):
            values = getattr(result, field)[0, slots]
            np.testing.assert_array_equal(values, getattr(separated, field)[0, slots], err_msg=field)
            np.testing.assert_array_equal(values, np.broadcast_to(values[0], values.shape), err_msg=field)
