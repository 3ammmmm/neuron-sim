import mujoco
import numpy as np
import pytest

from neuron_sim.contact.core.contact_assemble import reference as contact_assemble
from neuron_sim.contact.hfield.contact_group_slot_map import contact_group_slot_map
from neuron_sim.contact.slots.gather_contact_geometry import gather_contact_geometry
from neuron_sim.runtime import loader
from neuron_sim.runtime.layout_contact import make_contact_layout
from tests.contact.hfield.test_contact_group_slot_map import _group, _scene
from tests.contact.slots.test_multirecord_slot_map import MODEL
from tests.support import fixtures as testing


def _maps(layout, sources, data):
    groups = [_group(layout, sources, data, dim, 1) for dim in np.unique(layout.contact_dim)]
    return contact_group_slot_map([source.ncon for source in sources], layout.ncon_max, groups)


def _check(actual, contact, rows, dtype):
    expected = {'contact_' + field: getattr(contact, field)[rows] for field in ('geom', 'dist', 'pos', 'frame')}
    expected['contact_frame'] = expected['contact_frame'].reshape(-1, 3, 3)
    testing.assert_fields(actual, expected, 'contact_assemble', dtype=dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 2])
def test_current_frame(dtype, nenv):
    from tests.support.mujoco_reference import mjref

    mjm = mujoco.MjModel.from_xml_string(MODEL)
    if dtype == np.float32:
        mjm = mjref.round_model_f32(mjm)
    model = loader.put_model(mjm)
    layout = make_contact_layout(model)
    data = loader.make_data(model, nenv, dtype)
    previous = None
    for retired in (False, True):
        sources = []
        for env in range(nenv):
            source = mujoco.MjData(mjm)
            source.qpos[:3] = [0, .5 if retired and env == 0 else .02 * env, 0]
            source.qpos[3:] = [.0222, .0387, 2.089, -.488, .676, .023, -.552]
            source.qpos[6:] /= np.linalg.norm(source.qpos[6:])
            source.qpos[:] = source.qpos.astype(dtype)
            mujoco.mj_kinematics(mjm, source)
            source.geom_xpos[:] = source.geom_xpos.astype(dtype)
            source.geom_xmat[:] = source.geom_xmat.astype(dtype)
            mujoco.mj_collision(mjm, source)
            data.geom_xpos[env] = source.geom_xpos
            data.geom_xmat[env] = source.geom_xmat.reshape(-1, 3, 3)
            sources.append(source)
        data = contact_assemble.run(model, data)
        maps = _maps(layout, sources, data)
        actual = gather_contact_geometry(data, *maps)
        np.testing.assert_array_equal([len(records['contact_geom']) for records in actual], [5 - retired, 5][:nenv])
        for records, source in zip(actual, sources, strict=True):
            _check(records, source.contact, slice(None), dtype)
        if retired:
            with pytest.raises(ValueError, match='active slots'):
                gather_contact_geometry(data, *previous)
        previous = maps

        contact = sources[0].contact
        pair = np.flatnonzero(contact.geom[:, 0] == mjm.geom('cap').id)
        assert len(pair) == 2
        slots = maps[1][0, pair]
        frames = data.contact_frame.copy()
        frames[0, slots] = frames[0, slots[::-1]]
        swapped = gather_contact_geometry(data.replace(contact_frame=frames), *maps)
        with pytest.raises(AssertionError, match='contact_frame:'):
            _check(swapped[0], contact, slice(None), dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_dropped_rows_and_empty_environment(dtype):
    layout, sources, data = _scene(1, 3, dtype)
    actual = gather_contact_geometry(data, *_maps(layout, sources, data))
    for env, (records, source) in enumerate(zip(actual, sources, strict=True)):
        contact = source.contact
        fixed = np.flatnonzero(contact.dim == 1)
        capped = np.flatnonzero(contact.dim == 3)
        ranked = capped[np.argsort(contact.dist[capped], kind='stable')]
        retained = ranked[:2].copy()
        if env == 1 and dtype == np.float32:
            assert contact.dist[ranked[1]] == contact.dist[ranked[2]]
            if np.any(np.all(records['contact_geom'] == contact.geom[ranked[2]], axis=1)):
                retained[1] = ranked[2]
        _check(records, contact, np.sort(np.r_[fixed, retained]), dtype)
