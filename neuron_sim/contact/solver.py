"""Contact topic: its option table, its options and its solver handle.

Collision detection runs in every rigid step: broadphase, the narrowphase family of each geometry pair
in the model, and contact assembly. ``Options(material=table)`` adds same-frame contact materials: a
per-environment ``(ngeom, 2)`` table whose restitution is mixed by ``restitution_rule`` and raises the
contact normal rows after soft assembly. ``Options(cones=...)`` attaches analytic cones to box carriers
before the step is planned. ``Options(nonconvex=True)`` (or a mapping of ``meshes``, ``max_parts`` and
``max_vertices``), given to ``ns.Sim(source, options=...)``, decomposes the model's mesh geoms into convex
pieces when the model is built (nonconvex_mesh); a model with decomposed meshes, built that way or passed
to ``ns.Sim`` as an engine model, assembles its contacts with nonconvex_contacts in place of
contact_assemble and reports them on the source geoms: inside the step ``contact_geom`` holds the model
(piece) geom ids that the contact rows, sensors and wrenches index model tables with, and
``nonconvex_mesh.source_geoms`` maps them to MJCF geom ids for ``sim.read`` and the queries
(``contact_slip_view`` keys and ``resident_contact_origin`` pairs included). ``Options(terms=...)`` names
operators that run before or after every step or after a reset; the contact topic has none yet. The handle
reads, writes and resets the declared material state.

What can be switched on (the host glue is in ``neuron_sim.contact.wiring``, one module per operator):

- ``sim.query(name, ...)`` on the current state, on every device: ``contact_pair_events`` (start, stay
  and end events per geom pair), ``contact_slip_view`` (slip, approach, spin and friction work per
  contact), ``contact_wrench_view`` (net force, torque and impulse one body exerts on another) and
  ``shape_query`` (sweep of one convex geom through the scene).
- ``sim.query(name)`` on a ``"simulator"`` or ``"trainium"`` Sim only (the units have no NumPy
  reference; a ``"cpu"`` Sim raises ``ops.DeviceUnavailable``): ``contact_without_force_rows``
  (contact-frame load of every slot, rowless slots kept), ``contact_adhesion_body_force`` and
  ``double_contact_body_wrench`` (contact wrench ``cfrc_ext`` on each body) and
  ``resident_contact_origin`` (the geom pair and candidate behind each slot).
- ``sim.tool('material_override_step', ...)``: installs committed material records into the table
  attached with ``Options(material=...)`` for the given environments.

An operator outside these is called by name through ``ns.ops``. ``pair_devices()`` tells which pairs of
geom shapes have a contact routine and on which devices that routine is verified, before a model is built.
"""

from dataclasses import dataclass
from itertools import combinations_with_replacement
from types import MappingProxyType

import numpy as np

from neuron_sim import ops
from neuron_sim.contact.core.cone_geometry import host as cone_geometry
from neuron_sim.contact.core.cone_geometry.static import Cone
from neuron_sim.contact.material import step_contact_material
from neuron_sim.contact.material.material_response_step.static import MaterialResponse
from neuron_sim.contact.wiring import (contact_adhesion_body_force, contact_pair_events, contact_slip_view,
                                        contact_without_force_rows, contact_wrench_view, double_contact_body_wrench,
                                        material_override_step, nonconvex_mesh, resident_contact_origin,
                                        shape_query)
from neuron_sim.errors import OptionsError
from neuron_sim.ops.operator import STATUS_DEVICES
from neuron_sim.runtime import attach, layout, step_extension
from neuron_sim.runtime.attach import Attachment, Stage
from neuron_sim.runtime.layout_contact import PAIR_SHAPES, make_contact_layout, pair_family
from neuron_sim.runtime.plan import declarations
from neuron_sim.types import GeomType

__all__ = ['OPERATORS', 'Cone', 'Options', 'Solver', 'pair_devices']

_KINDS = {'int': np.int32, 'bool': np.bool_, 'uint32': np.uint32, 'uint64': np.uint64}

OPERATORS = {
    'broadphase': Stage('step'),
    'cone_geometry': Stage('step', option='cones'),
    'contact_assemble': Stage('step'),
    'contact_material_dispatch': Stage('step', option='material'),
    'contact_material_rows': Stage('step', option='material'),
    'contact_material_step': Stage('step', option='material'),
    'contact_params': Stage('step'),
    'convex': Stage('step'),
    'convex_sat': Stage('step'),
    'hfield_pair_broadphase': Stage('step'),
    'material_response_rows': Stage('step', option='material'),
    'material_response_step': Stage('step', option='material'),
    'mesh': Stage('step'),
    'narrowphase_box_box': Stage('step'),
    'narrowphase_capsule_capsule': Stage('step'),
    'narrowphase_capsule_convex': Stage('step'),
    'narrowphase_capsule_cylinder': Stage('step'),
    'narrowphase_capsule_ellipsoid': Stage('step'),
    'narrowphase_cone': Stage('step'),
    'narrowphase_convex_convex': Stage('step'),
    'narrowphase_cylinder_cylinder': Stage('step'),
    'narrowphase_ellipsoid_cylinder': Stage('step'),
    'narrowphase_ellipsoid_ellipsoid': Stage('step'),
    'narrowphase_hfield_capsule': Stage('step'),
    'narrowphase_hfield_convex': Stage('step'),
    'narrowphase_hfield_sphere': Stage('step'),
    'narrowphase_plane_capsule': Stage('step'),
    'narrowphase_plane_convex': Stage('step'),
    'narrowphase_plane_cylinder': Stage('step'),
    'narrowphase_plane_ellipsoid': Stage('step'),
    'narrowphase_plane_sphere': Stage('step'),
    'narrowphase_sdf': Stage('step'),
    'narrowphase_sphere_capsule': Stage('step'),
    'narrowphase_sphere_convex': Stage('step'),
    'narrowphase_sphere_cylinder': Stage('step'),
    'narrowphase_sphere_ellipsoid': Stage('step'),
    'narrowphase_sphere_sphere': Stage('step'),
    'restitution_mix': Stage('step', option='material'),
    'restitution_target': Stage('step', option='material'),
    'sphere_ellipsoid_candidates': Stage('step'),
    'sphere_ellipsoid_native_deep': Stage('step'),
    'step_contact_material': Stage('step', option='material'),
    'contact_adhesion_body_force':
        Stage('query', reads={'sim': 'sim', 'device': 'device'}, entry=contact_adhesion_body_force.run),
    'contact_candidate_identity':
        Stage('standalone', reason='static candidate codes and slot-to-pair lookup of resident contact plans; '
                                   'no step stage'),
    'contact_candidate_provenance':
        Stage('standalone', reason='traces contact slots of a finished assembly back to their candidates; '
                                   'no step stage'),
    'contact_pair_events': Stage('query', reads={'sim': 'sim', 'device': 'device'}, entry=contact_pair_events.run),
    'contact_pair_inputs':
        Stage('standalone', reason='model-only gather indices for resident narrowphase inputs; no step stage'),
    'contact_record_unpack':
        Stage('standalone', reason='restores MuJoCo contact record order from slots; Sim never builds that order'),
    'contact_slip_view': Stage('query', reads={'sim': 'sim', 'device': 'device'}, entry=contact_slip_view.run),
    'contact_without_force_rows':
        Stage('query', reads={'sim': 'sim', 'device': 'device'}, entry=contact_without_force_rows.run),
    'contact_wrench_view':
        Stage('query', reads={'sim': 'sim', 'device': 'device', 'geom_bodyid': 'model.geom_bodyid'},
              entry=contact_wrench_view.run),
    'double_contact_body_wrench':
        Stage('query', reads={'sim': 'sim', 'device': 'device'}, entry=double_contact_body_wrench.run),
    'material_override_step':
        Stage('tool', reads={'sim': 'sim', 'device': 'device', 'table': 'state.geom_material'},
              writes={'geom_material': 'state.geom_material'},
              entry=material_override_step.run),
    'mixed_contact_groups':
        Stage('standalone', reason='imports packed MuJoCo contact groups into slot banks; '
                                   'Sim never builds packed MuJoCo contacts'),
    'nonconvex_contacts': Stage('step', option='nonconvex', value=True),
    'nonconvex_mesh': Stage('step', option='nonconvex', value=True),
    'resident_contact_origin':
        Stage('query', reads={'sim': 'sim', 'device': 'device'}, entry=resident_contact_origin.run),
    'resident_contact_overflow':
        Stage('standalone', reason='the step commits contact counts and overflow in contact_compact; '
                                   'no separate stage'),
    'shape_query':
        Stage('query', reads={'sim': 'sim', 'device': 'device', 'geom_xpos': 'data.geom_xpos',
                              'geom_xmat': 'data.geom_xmat'},
              entry=shape_query.run),
}


@dataclass(frozen=True)
class Options:
    """Contact options.

    material          a per-environment ``(nenv, ngeom, 2)`` material table in the sim's dtype: declare the
                      material phase and the normal-row response with it as the initial ``geom_material``.
                      With ``nonconvex`` the model has more geoms than the MJCF (``model.ngeom`` pieces,
                      ``model.nsourcegeom`` MJCF geoms): a table with one row per MJCF geom is expanded so
                      that every piece takes the row of its source geom; a table with one row per piece is
                      used as given. The stored ``geom_material`` has one row per piece either way, and
                      ``Solver.read``/``write`` and ``material_override_step`` work on those piece rows.
    restitution_rule  how two materials' restitution mix: ``"min"``, ``"max"``, ``"mean"`` or ``"product"``.
    cones             ``ns.contact.Cone(geom, radius, height, axis=3)`` declarations on box carriers,
                      attached to the model before the step is planned. ``geom`` is the MJCF geom id,
                      also with ``nonconvex``.
    nonconvex         ``True`` or a mapping of ``meshes``, ``max_parts`` and ``max_vertices``: decompose
                      the mesh geoms into convex pieces when ``ns.Sim(source, options=...)`` builds the
                      model from an MJCF path, MJCF text or ``mujoco.MjSpec`` (nonconvex_mesh); contacts
                      are then assembled by nonconvex_contacts and reported on the source geoms. Attached
                      later, it only checks that the model has decomposed meshes.
    terms             operator names (or ``ns.ops.Use(name, ...)``) that run before or after every step or
                      after a reset; the contact topic has none yet.

    Not named here: the queries ``contact_pair_events``, ``contact_slip_view``, ``contact_wrench_view``,
    ``shape_query``, ``contact_without_force_rows``, ``contact_adhesion_body_force``,
    ``double_contact_body_wrench`` and ``resident_contact_origin`` are called with ``sim.query``, and
    ``material_override_step`` (which needs ``material``) with ``sim.tool``; see the module docstring.
    """

    material: np.ndarray | None = None
    restitution_rule: str = 'mean'
    cones: tuple = ()
    nonconvex: object = False
    terms: tuple = ()

    topic = 'contact'

    def __post_init__(self):
        if self.material is None and self.restitution_rule != 'mean':
            raise OptionsError('contact Options.restitution_rule: restitution_rule mixes the material table and needs '
                               'material')
        if self.nonconvex is not False:
            nonconvex_mesh.settings(self.nonconvex)

    def build_model(self, source):
        """The engine model ``ns.Sim`` builds from ``source``: decomposed meshes with ``nonconvex``, else None.

        Parameters
        ----------
        source : str, path or mujoco.MjSpec
            MJCF path, MJCF text or spec given to ``ns.Sim``.

        Returns
        -------
        Model or None
            The model with its mesh geoms decomposed into convex pieces, or None without ``nonconvex``.

        Raises
        ------
        TypeError
            With ``nonconvex``, ``source`` is a compiled model.
        """
        if self.nonconvex is False:
            return None
        return nonconvex_mesh.build_model(source, self.nonconvex)

    def attach(self, sim):
        """Build the contact part of ``sim``; ``Sim.attach`` calls this.

        Parameters
        ----------
        sim : Sim
            The simulation being attached.

        Returns
        -------
        Attachment
            The contact :class:`Solver` handle, the model edit that adds ``cones`` and, with
            ``material``, the material step extensions and the initial ``geom_material``.

        Raises
        ------
        ValueError
            ``nonconvex`` is set but the model was not built with these options by ``ns.Sim``, or (when
            the model is prepared) a cone geom is out of range, repeated or not a box, its axis, radius
            or height is invalid, or the cones change the contact slots the simulation batch was built
            for (a box over a height field of more than four prisms): declare such a cone in the MJCF
            numeric ``neuron_sim_cones`` instead; or a ``material`` value is not finite, a restitution is
            outside [0, 1] or a minimum closing speed is negative (on every device).
        """
        if self.nonconvex is not False and 'geom_source' not in sim._model.arrays:
            raise OptionsError('contact Options.nonconvex: nonconvex decomposes the meshes when the model is built; '
                               'pass '
                               'the options to ns.Sim(source, options=...)')
        prepare = None
        if self.cones:
            cones = tuple(self.cones)

            def prepare(model):
                return _attach_cones(model, cones)

        if self.material is None:
            return Attachment(solver=Solver(sim, self), prepare=prepare)
        material = self.material
        _check_material(material, 'contact Options.material: material', OptionsError)
        if _source_rows(sim._model, material):
            def initial(model, data):
                return {'geom_material': _piece_rows(model, material)}
        else:
            initial = {'geom_material': material}
        return Attachment(solver=Solver(sim, self),
                          extensions=step_contact_material.extensions(self.restitution_rule),
                          initial=initial, prepare=prepare)


def _check_material(table, what, error=ValueError):
    """Refuse a material table whose values are not physical, before it reaches any device.

    Every value must be finite, column 0 (restitution) in [0, 1] and column 1 (minimum closing speed)
    nonnegative. A table that is not numeric or not ``(..., 2)`` is left to the shape and dtype checks.

    Raises
    ------
    ValueError
        A value is out of range; the message names the first bad environment and geom row.
    """
    try:
        values = np.asarray(table, dtype=np.float64)
    except (TypeError, ValueError):
        return
    if values.ndim < 2 or values.shape[-1] != 2:
        return
    finite = np.isfinite(values).all(axis=-1)
    bad = ~finite | (np.where(finite, values[..., 0], 0) < 0) | (np.where(finite, values[..., 0], 0) > 1)
    bad |= np.where(finite, values[..., 1], 0) < 0
    if not bad.any():
        return
    where = np.argwhere(bad)[0]
    rows = int(bad.sum())
    if len(where) >= 2:
        place = f'env {int(where[-2])} geom row {int(where[-1])}'
    else:
        place = f'geom row {int(where[-1])}'
    restitution, threshold = values[tuple(where)]
    raise error(f'{what}: {place} has restitution {restitution:g} and minimum closing speed {threshold:g} '
                     f'({rows} bad row(s)); expected finite values, restitution in [0, 1] and a nonnegative '
                     'minimum closing speed')


def _source_rows(model, material):
    """Whether ``material`` has one row per MJCF geom of a model with decomposed meshes.

    When no mesh was split (``model.ngeom == model.nsourcegeom``) ``geom_source`` is the identity, so a table
    of either size is the same table.
    """
    return ('geom_source' in model.arrays and isinstance(material, np.ndarray) and material.ndim >= 2
            and material.shape[-2] == int(model.nsourcegeom))


def _piece_rows(model, material):
    """``material`` with one row per model (piece) geom: every piece takes the row of its MJCF source geom."""
    return np.ascontiguousarray(material[..., np.asarray(model.arrays['geom_source']), :])


def _geom_label(model, geom):
    names = model.names.tobytes()
    start = int(model.name_geomadr[geom])
    label = names[start:names.index(b'\0', start)].decode()
    return repr(label) if label else f'#{geom}'


def _attach_cones(model, cones):
    """``cone_geometry.attach(model, cones)``, refused when the cones change the contact layout.

    The simulation batch (candidate and contact arrays) was built for ``model``. A box that carries a
    cone keeps four fixed slots against a height field, while a plain box over a field of more than four
    prisms gets a moving window; attaching the cone later would leave the batch sized for the old layout.
    """
    before = make_contact_layout(model)
    result = cone_geometry.attach(model, cones)
    after = make_contact_layout(result)
    if (before.ncand, before.ncon_max, dict(before.candidates)) == (after.ncand, after.ncon_max,
                                                                       dict(after.candidates)):
        return result
    where = ''
    for key, rows in before.candidates.items():
        if after.candidates.get(key) != rows:
            first, second = int(key[0]), int(key[1])
            field, carrier = ((first, second) if model.geom_type[first] == GeomType.HFIELD
                              else (second, first))
            where = f' (box {_geom_label(model, carrier)} over height field {_geom_label(model, field)})'
            break
    raise OptionsError('contact Options.cones: the cones change the contact slots the simulation was built '
                       f'for{where}; '
                       'declare the cone in the MJCF numeric neuron_sim_cones (box geom id and signed axis, the box '
                       'sized to the cone) so the model is built with it')


class Solver(attach.Solver):
    """Handle of the contact topic; state exists only when a material table is attached.

    ``Options.attach`` builds the handle; reach it with ``sim.solver('contact')``.

    Parameters
    ----------
    sim : Sim
        The simulation the topic is attached to.
    options : Options
        The contact options that were attached.
    """

    topic = 'contact'
    OPERATORS = OPERATORS

    @property
    def fields(self):
        """``{name: (shape, dtype)}`` of the declared material state; empty without a material table."""
        sim = self._sim
        specs = [spec for item in declarations(sim._model) if isinstance(item, MaterialResponse) for spec in item.state]
        return MappingProxyType({
            spec.name: (layout.field_shapes(spec, sim._model)[0], np.dtype(_KINDS.get(spec.kind, sim._data.dtype)))
            for spec in specs
        })

    def _names(self, names):
        fields = self.fields
        unknown = sorted(set(names) - set(fields))
        if unknown:
            raise ValueError(f'contact solver: no field {", ".join(unknown)}; '
                             f'fields: {", ".join(fields) or "none (attach a material table)"}')
        return tuple(dict.fromkeys(names)) or tuple(fields)

    def read(self, *fields, env_ids=None):
        """Return a copy of declared material state.

        Parameters
        ----------
        *fields : str
            Field names out of ``self.fields``; none reads them all.
        env_ids : sequence of int, optional
            Environments to read; None (default) reads all.

        Returns
        -------
        dict of str to ndarray
            Each field, environment axis first; empty without a material table.

        Raises
        ------
        ValueError
            A name is not a field.
        """
        names = self._names(fields)
        if not names:
            return {}
        state = step_extension.read_state(self._sim)
        if env_ids is None:
            return {name: state[name] for name in names}
        ids = self._sim._env_ids(env_ids)
        return {name: state[name][ids] for name in names}

    def write(self, env_ids=None, **fields):
        """Replace the material table ``geom_material`` of the whole batch for subsequent steps.

        The other material fields are recomputed by the material phase in every step and are not writable.

        Parameters
        ----------
        env_ids : None
            Must be None: a write replaces every environment.
        **fields : ndarray
            ``geom_material`` of shape ``(nenv, ngeom, 2)`` and the batch dtype; on a model with
            decomposed meshes ``ngeom`` counts the convex pieces, not the MJCF geoms.

        Raises
        ------
        ValueError
            A name is not a field or is not ``geom_material``, the array has the wrong shape or dtype, or a
            value is not finite, a restitution is outside [0, 1] or a minimum closing speed is negative.
        NotImplementedError
            ``env_ids`` is given.
        """
        self._names(fields)
        outputs = sorted(set(fields) - {'geom_material'})
        if outputs:
            raise ValueError(f'contact solver: {", ".join(outputs)} are recomputed by the material phase each step; '
                             'only geom_material is writable')
        if env_ids is not None:
            raise NotImplementedError('contact solver: write replaces the whole batch; env_ids is not available')
        if 'geom_material' in fields:
            _check_material(fields['geom_material'], 'contact solver: geom_material')
        attach.write_state(self._sim, **fields)

    def reset(self, env_ids=None):
        """Restore the selected environments, rigid state and declared material state included.

        Parameters
        ----------
        env_ids : sequence of int, optional
            Environments to reset; None (default) resets all.
        """
        step_extension.reset(self._sim, env_ids)


def pair_devices():
    """Which pairs of geom shapes have a contact routine, and the devices on which it is verified.

    The table is read from the status of each pair's narrowphase operator, so it follows the engine as
    those operators gain kernels. It says where a routine is verified, not where it may run: no pair
    with a routine is refused by device. A pair is routed as the contact layout routes it: box and mesh
    share the convex routines, except that two boxes use ``narrowphase_box_box``. The height-field rows
    agree with ``ns.terrain.contact_shapes()``. Boxes that carry an analytic cone (``Options(cones=...)``)
    and SDF geoms are not listed.

    Returns
    -------
    dict of (str, str) to tuple of str
        Every unordered pair of the shapes ``"plane"``, ``"hfield"``, ``"sphere"``, ``"capsule"``,
        ``"ellipsoid"``, ``"cylinder"``, ``"box"`` and ``"mesh"``, each key in that order (36 keys), to
        the devices on which its routine is verified: ``("cpu", "simulator", "trainium")``,
        ``("cpu", "simulator")`` or ``("cpu",)``. An empty tuple means no contact on any device: a plane
        never touches a plane or a height field, and a model whose geoms of any other such pair can touch
        is refused when it is built (set those geoms' ``contype`` and ``conaffinity`` to 0 or exclude the
        pair).

    Examples
    --------
    >>> import neuron_sim as ns
    >>> table = ns.contact.pair_devices()
    >>> "cpu" in table["sphere", "box"]
    True
    >>> table["plane", "hfield"]
    ()
    """
    table = {}
    for first, second in combinations_with_replacement(PAIR_SHAPES, 2):
        family = pair_family(first, second)
        table[first, second] = () if family is None else STATUS_DEVICES[ops.get('narrowphase_' + family).status]
    return table
