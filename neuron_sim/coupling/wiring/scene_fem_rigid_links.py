"""The FEM-to-rigid attachments of a world-space FEM scene, as the declaration of the fem-rigid link.

``sim.tool('scene_fem_rigid_links', scene=..., asset=None, node_id=None, element_id=None, link_id=None)``
parses the scene's explicit attachments and builds, from those of one asset (``asset``; by default the only
asset the links name), the ``declaration`` that ``Link('fem', 'rigid', mesh=..., declaration=...)`` takes:
owner tetrahedron, barycentric weights, body slot and COM-relative anchor per link. Scene bodies are matched
to the Sim's model bodies by name. ``node_id`` and ``element_id`` are the identities of the FEM mesh the link
will carry (by default its node and element slots), ``link_id`` those of the links (by default their order).
Returns the parsed links and the declaration.
"""

from typing import NamedTuple

import numpy as np

__all__ = ['SceneLinks', 'run']


class SceneLinks(NamedTuple):
    links: list
    declaration: object


def _bodies(model):
    """Model body slot by body name."""
    names = model.names.tobytes()
    return {names[start:names.index(b'\0', start)].decode(): slot for slot, start in enumerate(model.name_bodyadr)}


def run(sim, scene, asset=None, node_id=None, element_id=None, link_id=None):
    from neuron_sim.coupling.fem_rigid.fem_rigid_exchange import reference as exchange
    from neuron_sim.coupling.fem_rigid.scene_fem_rigid_links import parse_fem_rigid_links

    links = parse_fem_rigid_links(scene)
    named = sorted({link.asset for link in links})
    if asset is None:
        if len(named) != 1:
            raise ValueError(f'scene_fem_rigid_links: the links name assets {named}; choose one with asset=')
        asset = named[0]
    chosen = [link for link in links if link.asset == asset]
    if not chosen:
        raise ValueError(f'scene_fem_rigid_links: no link names asset {asset!r}')
    slots = _bodies(sim._model)
    names = list(scene['bodies'])
    missing = sorted({names[link.body_id] for link in chosen} - slots.keys())
    if missing:
        raise ValueError(f'scene_fem_rigid_links: scene bodies {missing} are not bodies of the model')
    mesh = scene['assets'][asset]
    dtype = sim._data.dtype
    reference = np.asarray(mesh['reference'], dtype)
    tets = np.asarray(mesh['tets'], np.int32)
    declaration = exchange.bind(
        reference, tets, np.stack([link.point for link in chosen]).astype(dtype),
        np.array([[link.tet] for link in chosen]),
        np.array([slots[names[link.body_id]] for link in chosen]),
        np.stack([link.local_anchor for link in chosen]).astype(dtype), sim._model.nbody,
        node_id=node_id, element_id=element_id, link_id=link_id)
    return SceneLinks(links, declaration)
