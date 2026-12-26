"""One slot and one geom-local hull per sphere–convex pair."""

from dataclasses import replace

import numpy as np

from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.core.mesh import make_convex
from neuron_sim.types import Binding, GeomType

STAGES = ('mj_kinematics',)
BINDING = Binding('narrowphase_sphere_convex',
                  ('geom_xpos', 'geom_xmat', 'cand_dist', 'cand_pos', 'cand_frame', 'pair_hit',
                   'flags', 'overflow_count'),
                  ('cand_dist', 'cand_pos', 'cand_frame', 'contact_dist', 'contact_pos', 'contact_frame',
                   'contact_geom', 'contact_dim', 'contact_includemargin', 'contact_friction', 'contact_solref',
                   'contact_solreffriction', 'contact_solimp', 'contact_cand', 'ncon', 'flags', 'overflow_count'))


def _build(model):
    layout = make_contact_layout(model)
    for family in layout.families:
        if family.name != 'sphere_convex':
            continue
        meshes = make_convex(model)
        pairs = []
        for sphere, convex in layout.pair_geom[family.pairs]:
            index = meshes.geom_convex[convex]
            if index < 0:
                raise ValueError(f'No collision hull for geom {convex}')
            hull = meshes.hulls[index]
            if model.geom_type[convex] == GeomType.BOX:
                axis = np.argmax(np.abs(hull.face_normal), axis=1)
                order = np.argsort(2 * axis + (hull.face_normal.max(axis=1) > 0))
                hull = replace(hull, face=hull.face[order], face_nvert=hull.face_nvert[order],
                               face_normal=hull.face_normal[order])
            pairs.append((sphere, convex, hull))
        return family, tuple(pairs)
    return None


def tables(model):
    return model.cache(('narrowphase_sphere_convex', 'tables'), lambda: _build(model))


def feature_tables(hull):
    """Local xyz-by-feature columns; missing polygon sides repeat a zero-length side."""
    polygon = hull.vert[hull.face]
    sides = np.cross(np.roll(polygon, -1, axis=1) - polygon, hull.face_normal[:, None])
    start, end = hull.vert[hull.edge].transpose(1, 0, 2)
    return (hull.face_normal.T, polygon[:, 0].T,
            tuple((polygon[:, index].T, side.T) for index, side in enumerate(sides.swapaxes(0, 1))),
            start.T, (end - start).T)
