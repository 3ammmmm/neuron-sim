"""Replay the convex-transition tetrahedron with moving and non-crossing lanes in one batch."""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST
from neuron_sim.contact.hfield.hfield_convex_pair import contacts
from neuron_sim.contact.hfield.hfield_convex_route.reference import route
from tests.contact.hfield.test_hfield_convex_transition import _poses, _scene
from tests.contact.hfield.test_hfield_box_prism import _match
from tests.support.cases.hfield_convex_c_cases import TETRA_XML
from tests.contact.hfield.test_hfield_convex_cross_cell_source import _source
from tests.contact.hfield.test_hfield_convex_pair import _overlap, _parallel_candidates, _prism
from tests.support import compiled

FIELDS = ('cand_dist', 'cand_pos', 'cand_frame')
SEGMENT = 'narrowphase_hfield_mesh'


def _snapshot(model, pair_geoms, width, step, dtype):
    states = _poses(model, (.24 if step else 0., .01 if step else 0.), .41, dtype)
    tied = mujoco.MjData(model)
    tied.qpos[:] = tied.qpos.astype(dtype)
    mujoco.mj_kinematics(model, tied)
    tied.geom_xpos[:] = tied.geom_xpos.astype(dtype)
    tied.geom_xmat[:] = tied.geom_xmat.astype(dtype)
    states.append(tied)
    lanes = [np.stack([getattr(state, name)[geom] for state in states]).astype(dtype).reshape(-1, 3, cols)
             for geom in pair_geoms for name, cols in [('geom_xpos', 1), ('geom_xmat', 3)]]
    references = []
    for index, state in enumerate(testing.staged(model, states, 'mj_collision')):
        if index != 2:
            assert state.ncon == 1
            row, col, tri = _source(model, state.contact[0])
            slots = [2 * (row * (model.hfield_ncol[0] - 1) + col) + tri]
        else:
            mesh = pair_geoms[1]
            solid = model.mesh_vert.astype(np.float64) @ state.geom_xmat[mesh].reshape(3, 3).T + state.geom_xpos[mesh]
            slots = [slot for slot in range(width) if _overlap(_prism(model, state, slot), solid)]
        local = {}
        for slot, contact in zip(slots, state.contact, strict=True):
            np.testing.assert_array_equal(contact.geom, pair_geoms)
            points = (_parallel_candidates(_prism(model, state, slot), solid, contact)
                      if index == 2 and dtype == np.float32 else [contact.pos])
            local[slot] = [dict(cand_dist=np.asarray(contact.dist, dtype), cand_pos=point.astype(dtype),
                                cand_frame=contact.frame.astype(dtype).reshape(3, 3)) for point in points]
        references.append(local)
    if dtype == np.float32:
        assert any(len(choices) > 1 for choices in references[2].values())
    return lanes, references


def _check(fields, seeds, interval, refs, compare, lane_types):
    valid = fields[0][:, interval] < 0
    mask = np.array([[slot in refs[kind] for slot in range(len(interval))] for kind in lane_types])
    compare({'valid': valid}, {'valid': mask})
    errors = np.zeros(3)
    for env, kind in enumerate(lane_types):
        for slot, choices in refs[kind].items():
            actual = {name: field[env, interval[slot]] for name, field in zip(FIELDS, fields, strict=True)}
            match = _match(actual, choices, compare)
            errors = np.maximum(errors, [np.max(abs(actual[key] - match[key])) for key in FIELDS])
    for name, field, seed in zip(FIELDS, fields, seeds, strict=True):
        np.testing.assert_array_equal(field[:, interval][~mask], CONTACT_INACTIVE_DIST if name == 'cand_dist' else 0)
        np.testing.assert_array_equal(field[:, :interval.start], seed[:, :interval.start], strict=True)
        np.testing.assert_array_equal(field[:, interval.stop:], seed[:, interval.stop:], strict=True)
    return errors


@pytest.mark.parametrize('level,count', [pytest.param('float64', 3, marks=pytest.mark.simulator),
                                         pytest.param('nki', 1, marks=pytest.mark.simulator),
                                         pytest.param('nki', 7, marks=pytest.mark.simulator),
                                         pytest.param('nki', 129, marks=pytest.mark.simulator),
                                         pytest.param('bir', 129, marks=pytest.mark.compiled)])
def test_refresh(level, count, tmp_path):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.contact.hfield import hfield_mesh_refresh as _hfield_mesh_refresh
    from tests.support import kernel_contract_checks as _testing

    dtype = np.float64 if level == 'float64' else np.float32
    model, layout, pair, interval, terrain, hull = _scene(TETRA_XML, dtype)
    lane_types = np.arange(count) % 3
    tag = np.arange(1, count * layout.ncand + 1, dtype=dtype).reshape(count, -1)
    seeds = (-tag, tag[..., None] + np.arange(3, dtype=dtype),
             tag[..., None, None] + np.arange(9, dtype=dtype).reshape(3, 3))
    fields = numpy_ref = seeds
    group = (count + 127) // 128
    if level != 'float64':
        kernel = _hfield_mesh_refresh.build(loader.put_model(model).cast(dtype), group, layout, pair)
        assert kernel.sbuf_peak <= _conv.CAPACITY
    history = []
    for step in range(2):
        poses, refs = _snapshot(model, layout.pair_geom[pair], len(interval), step, dtype)
        local = contacts(terrain, hull, poses[0][..., 0], poses[1], poses[2][..., 0], poses[3])
        routed = route(layout, pair, tuple(value[lane_types] for value in local), *numpy_ref)
        numpy_ref = tuple(routed[key] for key in FIELDS)
        _check(numpy_ref, seeds, interval, refs,
               lambda got, want: testing.assert_fields(got, want, SEGMENT, dtype=dtype), lane_types)
        history.append([set(records) for records in refs])
        if level == 'float64':
            continue
        padded = np.arange(128 * group) % count
        args = [value[padded].reshape(shape) for value, shape in zip(
            (*[pose[lane_types] for pose in poses], *fields), kernel.shapes, strict=True)]
        if level == 'nki':
            with _testing.simulator_only():
                out = kernel.simulate_batch(*args)
        else:
            compiler = compiled.namespace()
            binary, out = compiler['compile_trn2'](kernel.function, *args, artifacts_dir=str(tmp_path / str(step)),
                                                   simulate_compiled=True)
            assert Path(binary).stat().st_size > 0
        fields = tuple(value.reshape(-1, *seed.shape[1:])[:count] for value, seed in zip(out, seeds, strict=True))

        def compare(got, want):
            _testing.assert_kernel_fields(SEGMENT, '*', got, want)

        _check(fields, seeds, interval, refs, compare, lane_types)
        unambiguous = (lane_types != 2)[:, None] & (numpy_ref[0] < 0)
        unambiguous[:, :interval.start] = unambiguous[:, interval.stop:] = False
        compare({key: value[unambiguous] for key, value in zip(FIELDS, fields, strict=True)},
                {key: value[unambiguous] for key, value in zip(FIELDS, numpy_ref, strict=True)})
    before, after = history
    assert {slot // 2 for slot in before[0]}.isdisjoint(slot // 2 for slot in after[0])
    assert before[1:] == after[1:]
