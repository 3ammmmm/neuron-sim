from dataclasses import replace

import mujoco
import numpy as np
import pytest

from tests.support import fixtures as testing
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, make_contact_layout
from neuron_sim.runtime.loader import put_model
from neuron_sim.contact.core import contact_params
from neuron_sim.contact.hfield.hfield_sphere_slot_ranges import hfield_sphere_slot_ranges
from neuron_sim.contact.core.mesh import make_convex
from neuron_sim.contact.hfield.hfield_candidate_scatter import scatter
from neuron_sim.contact.hfield.hfield_sphere_pair.reference import hfield_sphere_pair


def scene(dtype):
    mjm = mujoco.MjModel.from_xml_string('''<mujoco><asset>
      <hfield name="small" size="1 1 1 .25" nrow="2" ncol="2"/>
      <hfield name="large" size="1.5 1 1 .25" nrow="3" ncol="4"/></asset>
      <default><geom contype="0" conaffinity="0"/></default><worldbody>
      <geom name="left" type="hfield" hfield="small" pos="-4 0 0"/>
      <geom name="right" type="hfield" hfield="large" pos="4 0 0"/>
      <body><freejoint/><geom name="one" size=".14"/></body>
      <body><freejoint/><geom name="two" size=".18"/></body></worldbody><contact>
      <pair geom1="left" geom2="one" condim="3"/><pair geom1="right" geom2="two" condim="6"/>
      </contact></mujoco>''')
    for sizes in (mjm.geom_size, mjm.geom_rbound, mjm.hfield_size):
        sizes[:] = sizes.astype(dtype)
    return mjm, put_model(mjm).cast(dtype)


def prism_layout(model, fields):
    base = make_contact_layout(model)
    ranges, count = hfield_sphere_slot_ranges(fields, model.geom_dataid[base.pair_geom[:, 0]])
    assert ranges == (range(2), range(2, 14))
    family, = base.families
    candidates = {key: ((pair, ranges[pair].start, len(ranges[pair])),)
                  for key, ((pair, _, _),) in base.candidates.items()}
    return replace(base, ncand=count, families=(replace(family, slots=slice(0, count)),), candidates=candidates,
                   contact_dim=np.repeat(base.pair_dim, list(map(len, ranges))))


def write_candidates(model, layout, fields, poses, rotations, dtype):
    shape = (len(poses), layout.ncand)
    buffers = {name: np.full((*shape, *tail), np.nan, dtype)
               for name, tail in [('cand_dist', ()), ('cand_pos', (3,)), ('cand_frame', (3, 3))]}
    for entries in layout.candidates.values():
        for pair, start, width in entries:
            terrain, sphere = layout.pair_geom[pair]
            records = hfield_sphere_pair(fields[model.geom_dataid[terrain]], poses[:, terrain], rotations[:, terrain],
                                         poses[:, sphere], model.geom_size[sphere, 0])
            env, index = np.nonzero(records.valid)
            intervals = [(slot, 1) for slot in range(start, start + width)]
            buffers = scatter(**buffers, intervals=intervals, env=env, prism=records.prism_id[index],
                              offset=np.zeros_like(index), dist=records.dist[env, index], pos=records.pos[env, index],
                              frame=records.frame[env, index])
    return buffers


def check_record(buffers, params, env, slot, contact, dtype, *, tied_center=None, radius=None):
    got = {name: values[env, slot] for name, values in buffers.items()}
    want = dict(cand_dist=contact.dist, cand_pos=contact.pos, cand_frame=contact.frame.reshape(3, 3))
    if dtype == np.float32 and tied_center is not None and got['cand_frame'][0, 2] * contact.frame[2] < 0:
        sign = -np.sign(contact.frame[2])
        dist = -.125 - float(radius)
        want = dict(cand_dist=dist, cand_pos=tied_center - np.array([0, 0, sign * (radius + dist / 2)]),
                    cand_frame=np.array([[0., 0., sign], [0., 1., 0.], [-sign, 0., 0.]]))
    testing.assert_fields(dict(**got, contact_geom=params.geom[slot], contact_dim=params.dim[slot]),
                          dict(**want, contact_geom=contact.geom, contact_dim=contact.dim),
                          'narrowphase_hfield_sphere', dtype=dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 3])
def test_second_pair(dtype, nenv, monkeypatch):
    mjm, model = scene(dtype)
    fields = make_convex(model).hfields
    layout = prism_layout(model, fields)
    monkeypatch.setattr(contact_params, 'make_contact_layout', lambda _: layout)
    params = contact_params.make_contact_params(model)
    second_centers = [(2.75, -.3, -.125), (5.25, .25, .12), (5., .5, .12)][:nenv]
    second_slots = [(2,), (13,), (12, 13)][:nenv]
    for touching in (False, True):
        refs = []
        for xpos, ypos, zpos in second_centers:
            data = mujoco.MjData(mjm)
            data.qpos[:3] = np.array([-3.5, -.5, .1], dtype=dtype)
            data.qpos[7:10] = np.array([xpos, ypos, zpos if touching else 1.5], dtype=dtype)
            mujoco.mj_kinematics(mjm, data)
            mujoco.mj_collision(mjm, data)
            refs.append(data)
        poses = np.array([ref.geom_xpos for ref in refs], dtype=dtype)
        rotations = np.array([ref.geom_xmat for ref in refs], dtype=dtype).reshape(nenv, -1, 3, 3)
        buffers = write_candidates(model, layout, fields, poses, rotations, dtype)
        for env, ref in enumerate(refs):
            slots = (1, *second_slots[env]) if touching else (1,)
            active = buffers['cand_dist'][env] != CONTACT_INACTIVE_DIST
            np.testing.assert_array_equal(np.flatnonzero(active), slots)
            for name in ('cand_pos', 'cand_frame'):
                np.testing.assert_array_equal(buffers[name][env, ~active], 0)
            assert ref.ncon == len(slots)
            for slot, contact in zip(slots, ref.contact, strict=True):
                check_record(buffers, params, env, slot, contact, dtype,
                             tied_center=poses[env, 3] if env == 0 and slot == 2 else None,
                             radius=model.geom_size[3, 0])
        if not touching:
            first_pair = {name: values[:, :2].copy() for name, values in buffers.items()}
        else:
            for name, values in first_pair.items():
                np.testing.assert_array_equal(buffers[name][:, :2], values)
            mean_start = layout.ncand // layout.npair
            assert buffers['cand_dist'][0, 2] < 0 and buffers['cand_dist'][0, mean_start] == CONTACT_INACTIVE_DIST
