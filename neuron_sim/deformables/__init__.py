"""Deformable bodies in one call: shapes, samplers, materials and handles.

``Scene.add_deformable`` samples a shape, a surface mesh or a tetrahedral file (or takes tetrahedra and
particles as given), fills every array and
Options of the solver for its kind, and returns a handle that reads and writes the body per environment::

    import neuron_sim as ns
    from neuron_sim import deformables as nd

    scene = ns.Scene(dt=2e-3, integrator="euler")
    scene.add_plane()
    jelly = scene.add_deformable("mpm", nd.Box((0.2, 0.2, 0.2)), material=nd.MpmElastic(youngs_modulus=3e5),
                                 pos=(0, 0, 0.3), resolution=0.02, domain=((-0.5, -0.5, 0), (0.5, 0.5, 1)))
    sheet = scene.add_deformable("cloth", nd.Sheet((1.0, 1.0)), material=nd.Cloth(), pos=(0, 0, 1),
                                 resolution=0.05, pin=lambda p: p[:, 1] > 0.49)
    beam = scene.add_deformable("fem", file="beam.msh", material=nd.FemElastic(youngs_modulus=1e6),
                                pin=((-1, -1, -1), (-0.49, 1, 1)))
    sim = scene.build(nenv=4, device="cpu")
    jelly.advance(100)
    x = jelly.get_positions()            # (4, jelly.count, 3)

Kinds
    ``"mpm"`` (material point method: elastic solids, liquid, plastic, sand), ``"sph"`` (particle liquid),
    ``"pbd"`` (position-based solids, cloth and free particles), ``"fem"`` (tetrahedral finite elements),
    ``"cloth"`` (triangle membrane with bending) and ``"cable"`` (rods along a polyline).

The call
    ``scene.add_deformable(kind, shape, *, mesh=None, file=None, tets=None, points=None, material=None,
    name=None, pos, quat, scale, resolution=None, sampler="grid", seed=0, velocity=(0, 0, 0), pin=None,
    attach=None, couple=None, domain=None, **options)``. Give exactly one of ``shape`` (:class:`Box`,
    :class:`Sphere`, :class:`Ellipsoid`, :class:`Cylinder`, :class:`Capsule`, :class:`Mesh`, :class:`Sheet`
    for cloth, :class:`Polyline` for a cable), ``mesh`` (a surface mesh file or arrays), ``file`` (a
    tetrahedral file, for fem and PBD solids), ``tets`` (tetrahedral arrays or a ``ns.usd.tet_meshes``
    layout, for fem and PBD solids) and ``points`` (particle positions or ``ns.usd.particles`` sets, for
    mpm, sph and PBD particles). ``resolution`` is the sampling spacing in metres; mass comes from the
    material's density. ``pin`` fixes points; ``attach`` ties points to a rigid body; ``couple`` lets SPH
    bodies push and be pushed by rigid bodies. MPM bodies meet the walls of their grid domain and the
    scene's ground planes. Selectors for ``pin`` and ``attach`` are a boolean mask, point indices, a
    function of the points or a world box ``((lower), (upper))``.

Samplers
    :func:`sample_particles` (grid or Poisson-disk, seeded), :func:`tetrahedralize` (a structured voxel
    split by default; the optional ``tetgen`` and ``pytetwild`` packages when asked for), :func:`tet_mesh`
    (from arrays or :func:`load_tets`: ``.msh``, ``.vtk``, ``.node`` + ``.ele``), :func:`surface_mesh`,
    :func:`cable_path` and :func:`surface_points`; :func:`point_particles` takes given points as particles
    (spacing given or the median nearest distance). :func:`load_surface` reads OBJ and STL itself and every
    other format through the optional ``trimesh`` package. The same inputs and seed give the same arrays.

Materials
    Small frozen dataclasses in SI units, checked when made: :class:`MpmElastic`, :class:`MpmLiquid`,
    :class:`MpmPlastic`, :class:`MpmSand`, :class:`SphLiquid`, :class:`FemElastic`, :class:`FemPlastic`,
    :class:`FemViscoelastic`, :class:`PbdElastic`, :class:`PbdCloth`, :class:`PbdParticles`,
    :class:`Cloth` and :class:`Cable`. Some run on the host devices only (``"cpu"``, ``"simulator"``);
    each class lists its ``devices``.

What is refused
    Models the steps do not implement (listed in :data:`NOT_AVAILABLE`), pinning MPM or SPH particles,
    ``attach`` for MPM and SPH, ``couple`` for every kind but SPH (the MPM-rigid coupling step applies no
    weight and no stress to the particles, so an MPM body is not coupled), two kinds that each need their
    own coupling link in one simulation, a material on a device it does not run on, and contact with mesh
    or height-field geoms. Every refusal is a ``SceneError`` that says what to do instead.

The handle (:class:`DeformableEntity`) gives ``count``, ``rest_positions``, ``edges``, ``faces``, ``tets``
and ``pinned`` at once, and after the build ``get_positions``, ``get_velocities``, ``set_positions``,
``set_velocities``, ``get_pos``, ``get_vel`` and ``advance``. ``sim.entity(name)`` returns the same handle.

Importing this package imports nothing else; each public name is loaded on first use.
"""

# Public name -> (module, attribute); an attribute of None means the module itself.
_LAZY = {
    # Shapes.
    "Placement": ("neuron_sim.deformables.shapes", "Placement"),
    "Box": ("neuron_sim.deformables.shapes", "Box"),
    "Sphere": ("neuron_sim.deformables.shapes", "Sphere"),
    "Ellipsoid": ("neuron_sim.deformables.shapes", "Ellipsoid"),
    "Cylinder": ("neuron_sim.deformables.shapes", "Cylinder"),
    "Capsule": ("neuron_sim.deformables.shapes", "Capsule"),
    "Mesh": ("neuron_sim.deformables.shapes", "Mesh"),
    "Sheet": ("neuron_sim.deformables.shapes", "Sheet"),
    "Polyline": ("neuron_sim.deformables.shapes", "Polyline"),
    # Samplers.
    "Particles": ("neuron_sim.deformables.samplers", "Particles"),
    "TetMesh": ("neuron_sim.deformables.samplers", "TetMesh"),
    "Surface": ("neuron_sim.deformables.samplers", "Surface"),
    "CablePath": ("neuron_sim.deformables.samplers", "CablePath"),
    "sample_particles": ("neuron_sim.deformables.samplers", "sample_particles"),
    "point_particles": ("neuron_sim.deformables.samplers", "point_particles"),
    "tetrahedralize": ("neuron_sim.deformables.samplers", "tetrahedralize"),
    "tet_mesh": ("neuron_sim.deformables.samplers", "tet_mesh"),
    "surface_mesh": ("neuron_sim.deformables.samplers", "surface_mesh"),
    "cable_path": ("neuron_sim.deformables.samplers", "cable_path"),
    "surface_points": ("neuron_sim.deformables.samplers", "surface_points"),
    # Mesh files.
    "load_surface": ("neuron_sim.deformables.mesh_files", "load_surface"),
    "load_tets": ("neuron_sim.deformables.mesh_files", "load_tets"),
    # Materials.
    "MpmElastic": ("neuron_sim.deformables.materials", "MpmElastic"),
    "MpmLiquid": ("neuron_sim.deformables.materials", "MpmLiquid"),
    "MpmPlastic": ("neuron_sim.deformables.materials", "MpmPlastic"),
    "MpmSand": ("neuron_sim.deformables.materials", "MpmSand"),
    "SphLiquid": ("neuron_sim.deformables.materials", "SphLiquid"),
    "FemElastic": ("neuron_sim.deformables.materials", "FemElastic"),
    "FemPlastic": ("neuron_sim.deformables.materials", "FemPlastic"),
    "FemViscoelastic": ("neuron_sim.deformables.materials", "FemViscoelastic"),
    "PbdElastic": ("neuron_sim.deformables.materials", "PbdElastic"),
    "PbdCloth": ("neuron_sim.deformables.materials", "PbdCloth"),
    "PbdParticles": ("neuron_sim.deformables.materials", "PbdParticles"),
    "Cloth": ("neuron_sim.deformables.materials", "Cloth"),
    "Cable": ("neuron_sim.deformables.materials", "Cable"),
    "NOT_AVAILABLE": ("neuron_sim.deformables.materials", "NOT_AVAILABLE"),
    # Handles.
    "DeformableEntity": ("neuron_sim.deformables.handles", "DeformableEntity"),
    # FEM tables.
    "fem_tables": ("neuron_sim.deformables.build_fem", "fem_tables"),
    "fem_mesh": ("neuron_sim.deformables.build_fem", "fem_mesh"),
    "fem_state": ("neuron_sim.deformables.build_fem", "fem_state"),
    # Modules.
    "shapes": ("neuron_sim.deformables.shapes", None),
    "samplers": ("neuron_sim.deformables.samplers", None),
    "mesh_files": ("neuron_sim.deformables.mesh_files", None),
    "materials": ("neuron_sim.deformables.materials", None),
    "rigid_surfaces": ("neuron_sim.deformables.rigid_surfaces", None),
    "bodies": ("neuron_sim.deformables.bodies", None),
    "handles": ("neuron_sim.deformables.handles", None),
    "build_mpm": ("neuron_sim.deformables.build_mpm", None),
    "build_sph": ("neuron_sim.deformables.build_sph", None),
    "build_fem": ("neuron_sim.deformables.build_fem", None),
    "build_pbd": ("neuron_sim.deformables.build_pbd", None),
    "build_cloth": ("neuron_sim.deformables.build_cloth", None),
    "build_cable": ("neuron_sim.deformables.build_cable", None),
    "assembly": ("neuron_sim.deformables.assembly", None),
}

__all__ = [
    "Placement",
    "Box",
    "Sphere",
    "Ellipsoid",
    "Cylinder",
    "Capsule",
    "Mesh",
    "Sheet",
    "Polyline",
    "Particles",
    "TetMesh",
    "Surface",
    "CablePath",
    "sample_particles",
    "point_particles",
    "tetrahedralize",
    "tet_mesh",
    "surface_mesh",
    "cable_path",
    "surface_points",
    "load_surface",
    "load_tets",
    "MpmElastic",
    "MpmLiquid",
    "MpmPlastic",
    "MpmSand",
    "SphLiquid",
    "FemElastic",
    "FemPlastic",
    "FemViscoelastic",
    "PbdElastic",
    "PbdCloth",
    "PbdParticles",
    "Cloth",
    "Cable",
    "NOT_AVAILABLE",
    "DeformableEntity",
    "fem_tables",
    "fem_mesh",
    "fem_state",
    "shapes",
    "samplers",
    "mesh_files",
    "materials",
    "rigid_surfaces",
    "bodies",
    "handles",
    "build_mpm",
    "build_sph",
    "build_fem",
    "build_pbd",
    "build_cloth",
    "build_cable",
    "assembly",
]


def __getattr__(name):
    """Import the module behind a public name on first use and keep the result."""
    try:
        module_name, attribute = _LAZY[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    from importlib import import_module

    value = import_module(module_name)
    if attribute is not None:
        value = getattr(value, attribute)
    globals()[name] = value
    return value


def __dir__():
    return sorted(__all__)
