# Wiring audit B: public unwired operators of eleven topics

Audit of 2026-12-27. Scope: every public operator (`internal=False`) of the topics coupling, fem, sph, cloth, contact, cable, envs, io, rigid, constraint and runtime that `neuron_sim/ops/_manifest.py` marked `wired: False` before this audit: **326 operators**. The other topics are in the A audit. This page lives under `docs/design/` because `docs/operators/` holds generated pages only.

## Classes

- **a**: a building block or stage that the Sim already uses. The manifest rule missed it; the rule is fixed and the operator now reads `wired: True` .
- **b**: a standalone utility. It runs by name (`ns.ops.run`, or `ns.ops.locate(name, "host")` for host code) or by importing its module. Nothing in the Sim step calls it, by design.
- **c**: a real feature the Sim cannot reach. The row says what wiring it needs.
- **d**: dead or a duplicate of wired code. The row gives the evidence. Nothing was deleted.

| Topic | Public unwired before | a | b | c | d | Unwired after |
|---|---:|---:|---:|---:|---:|---:|
| coupling | 55 | 55 | 0 | 0 | 0 | 0 |
| fem | 46 | 46 | 0 | 0 | 0 | 0 |
| sph | 39 | 39 | 0 | 0 | 0 | 0 |
| cloth | 37 | 37 | 0 | 0 | 0 | 0 |
| contact | 37 | 31 | 5 | 0 | 1 | 6 |
| cable | 34 | 34 | 0 | 0 | 0 | 0 |
| envs | 25 | 0 | 25 | 0 | 0 | 25 |
| io | 23 | 13 | 2 | 7 | 1 | 10 |
| rigid | 15 | 11 | 4 | 0 | 0 | 4 |
| constraint | 11 | 11 | 0 | 0 | 0 | 0 |
| runtime | 4 | 1 | 3 | 0 | 0 | 3 |
| **all** | **326** | **278** | **39** | **7** | **2** | **48** |

## What changed in the manifest rule

`tools/build_manifest.py` used to mark an operator wired only when static imports from `neuron_sim.sim` or a topic `solver.py` reached its modules. The step runs most option operators by name through `neuron_sim.ops`, so they read as unwired although the step calls them. The rule now also follows:

1. `ops.run`, `ops.reference`, `ops.locate`, `ops.build`, `ops.entry`, `ops.device_entry` and `ops.of_sim` with a literal name, solver rows the runtime runs by name, `Binding(segment, ...)` and top-level `SEGMENT` constants (the A audit's rule).
2. `partial(ops.run, name, ...)` (the FEM stress and advance options).
3. Forwarding helpers of another module, for example `_state.launch(name, ...)` in the contact query glue and `sph_open_boundary.run(name, ...)`.
4. f-string names such as `ops.locate(f'narrowphase_{family}', 'kernel')` in `contact_assemble` and `f'constraint_{family}'` in `constraint_assemble`. Only units that a solver table also places in the step (`Stage('step')`) count, so the pattern cannot mark anything the step does not declare. The match is wider than the names the code can form: `narrowphase_{family}` also matches the step rows `narrowphase_sdf` and `narrowphase_cone`, which are not layout families (`runtime/layout_contact.py` leaves SDF geoms out). Both are wired anyway by import: `narrowphase_cylinder_cylinder` and `narrowphase_capsule_cylinder` import `narrowphase_sdf`, and `contact_assemble` imports `narrowphase_cone`.
5. The step plan's segment list, `segment('<name>', stage)` in `runtime/plan.py`, which the launcher loads with `ops.locate`, and `replace(binding, segment=name)`.
6. `neuron_sim.randomize` and `neuron_sim.reset` as roots, like the solver modules: a Sim takes their Options (`sim.attach(ns.randomize.Options(...))`) and policies (`sim.reset(env_ids, policy=ns.reset.JointUniform(...))`).
7. Every role module of a reached unit: the runtime loads a unit by role (`ops.locate(name, role)` picks the role the device runs), so what its kernel imports is reached too (for example `cone_step` imports `cone_step_resident`).

Effect on the whole manifest (with the A rule): unwired operators 1,133 -> 347; public unwired 771 -> 69. Of the 326 operators in scope, the A rule alone leaves 94 unwired; the additions 2-7 above bring that to 48. `tools/check_package.py --strict` and `tools/build_docs_catalogue.py --check` pass. `tests/tools/test_build_manifest_wiring.py` holds one small tree per rule above.

## Still open

- **c, 7 operators, all USD readers.** `ns.usd.compile` reads a narrow rigid subset (Cube, Sphere, Cylinder, three joint types) and refuses or skips the rest. Each needs compile support first; none could be wired safely in this pass. Rows below say what each needs.
- **envs, 25 operators (b).** They are host layers the caller builds on top of GymBatch, JointBackend or envs.Scene. They import those entry modules, so the entry modules cannot import them back. Moving any into GymBatch (for example a `frame_skip` option on `interface_control_outcome`) is an API decision.
- **d, 2 operators.** `usd_mass_properties` and `resident_contact_overflow` repeat work that wired code does. Keep or remove is the maintainers' call.

## a: used by the Sim, now marked (278)

| Operator | Topic | Status | Evidence |
|---|---|---|---|
| `cable_bend_twist` | cable | simulator | By name: `ops.run('cable_bend_twist', ...)` in `cable/wiring/cable_bend_twist.py:32`. Solver row `Stage('query')`. |
| `cable_bending_heat` | cable | simulator | By name: `ops.run('cable_bending_heat', ...)` in `cable/wiring/cable_bending_heat.py:20`. Solver row `Stage('before')`. |
| `cable_buoyancy` | cable | simulator | By name: `ops.run('cable_buoyancy', ...)` in `cable/wiring/cable_buoyancy.py:20`. Solver row `Stage('before')`. |
| `cable_capstan` | cable | simulator | By name: `ops.run('cable_capstan', ...)` in `cable/wiring/cable_capstan.py:48`. Solver row `Stage('before')`. |
| `cable_convection` | cable | simulator | By name: `ops.run('cable_convection', ...)` in `cable/wiring/cable_convection.py:14`. Solver row `Stage('after')`. |
| `cable_dissipation_heat` | cable | simulator | By name: `ops.run('cable_dissipation_heat', ...)` in `cable/wiring/cable_dissipation_heat.py:14`. Solver row `Stage('after')`. |
| `cable_distributed_mass` | cable | simulator | By name: `ops.run('cable_distributed_mass', ...)` in `cable/wiring/cable_distributed_mass.py:48`. Solver row `Stage('before')`. |
| `cable_drag` | cable | simulator | By name: `ops.run('cable_drag', ...)` in `cable/wiring/cable_drag.py:20`. Solver row `Stage('before')`. |
| `cable_dynamic_pulley` | cable | simulator | By name: `ops.run('cable_dynamic_pulley', ...)` in `cable/wiring/cable_dynamic_pulley.py:45`. Solver row `Stage('before')`. |
| `cable_extension_twist` | cable | simulator | By name: `ops.run('cable_extension_twist', ...)` in `cable/wiring/cable_extension_twist.py:14`. Solver row `Stage('before')`. |
| `cable_guide` | cable | simulator | By name: `ops.run('cable_guide', ...)` in `cable/wiring/cable_guide.py:43`. Solver row `Stage('before')`. |
| `cable_heat` | cable | simulator | By name: `ops.run('cable_heat', ...)` in `cable/wiring/cable_heat.py:13`. Solver row `Stage('after')`. |
| `cable_layered_spool` | cable | simulator | By name: `ops.run('cable_layered_spool', ...)` in `cable/wiring/cable_layered_spool.py:44`. Solver row `Stage('before')`. |
| `cable_mass_load` | cable | simulator | By name: `ops.run('cable_mass_load', ...)` in `cable/wiring/cable_mass_load.py:34`. Solver row `Stage('before')`. |
| `cable_material_transport` | cable | simulator | By name: `ops.locate('cable_material_transport', ...)` in `cable/wiring/cable_material_transport.py:86`. Solver row `Stage('step', option='transport')`. |
| `cable_plastic_heat` | cable | simulator | By name: `ops.run('cable_plastic_heat', ...)` in `cable/wiring/cable_plastic_heat.py:18`. Solver row `Stage('after')`. |
| `cable_radiation` | cable | simulator | By name: `ops.run('cable_radiation', ...)` in `cable/wiring/cable_radiation.py:13`. Solver row `Stage('after')`. |
| `cable_reel_handoff` | cable | simulator | By name: `ops.run('cable_reel_handoff', ...)` in `cable/wiring/cable_reel_handoff.py:41`. Solver row `Stage('before')`. |
| `cable_reel_slider` | cable | simulator | By name: `ops.run('cable_reel_slider', ...)` in `cable/wiring/cable_reel_slider.py:36`. Solver row `Stage('before')`. |
| `cable_release` | cable | simulator | By name: `ops.run('cable_release', ...)` in `cable/wiring/cable_release.py:53`. Solver row `Stage('before')`. |
| `cable_restart` | cable | reference | By name: `ops.locate('cable_restart', ...)` in `cable/wiring/cable_restart.py:18`. Solver row `Stage('tool')`. |
| `cable_rotary_support` | cable | simulator | By name: `ops.run('cable_rotary_support', ...)` in `cable/wiring/cable_rotary_support.py:40`. Solver row `Stage('after')`. |
| `cable_scene_layout` | cable | reference | By name: `ops.locate('cable_scene_layout', ...)` in `cable/wiring/cable_scene_layout.py:12`. Solver row `Stage('tool')`. |
| `cable_section_motion` | cable | simulator | By name: `ops.run('cable_section_motion', ...)` in `cable/wiring/cable_section_motion.py:14`. Solver row `Stage('after')`. |
| `cable_shard_layout` | cable | reference | By name: `ops.locate('cable_shard_layout', ...)` in `cable/wiring/cable_shard_layout.py:8`. Solver row `Stage('tool')`. |
| `cable_shear` | cable | simulator | By name: `ops.run('cable_shear', ...)` in `cable/wiring/cable_shear.py:14`. Solver row `Stage('before')`. |
| `cable_slider_stop` | cable | simulator | By name: `ops.run('cable_slider_stop', ...)` in `cable/wiring/cable_slider_stop.py:31`. Solver row `Stage('before')`. |
| `cable_slider_train` | cable | simulator | By name: `ops.run('cable_slider_train', ...)` in `cable/wiring/cable_slider_train.py:29`. Solver row `Stage('before')`. |
| `cable_sliding_mass` | cable | simulator | By name: `ops.run('cable_sliding_mass', ...)` in `cable/wiring/cable_sliding_mass.py:27`. Solver row `Stage('before')`. |
| `cable_tapered_section` | cable | simulator | By name: `ops.run('cable_tapered_section', ...)` in `cable/wiring/cable_tapered_section.py:25`. Solver row `Stage('before')`. |
| `cable_thermal_bend` | cable | simulator | By name: `ops.run('cable_thermal_bend', ...)` in `cable/wiring/cable_thermal_bend.py:21`. Solver row `Stage('before')`. |
| `cable_thermal_junction` | cable | simulator | By name: `ops.run('cable_thermal_junction', ...)` in `cable/wiring/cable_thermal_junction.py:43`. Solver row `Stage('after')`. |
| `cable_twist_dissipation` | cable | simulator | By name: `ops.run('cable_twist_dissipation', ...)` in `cable/wiring/cable_twist_dissipation.py:22`. Solver row `Stage('after')`. |
| `scene_cable_spools` | cable | reference | By name: `ops.locate('scene_cable_spools', ...)` in `cable/wiring/scene_cable_spools.py:11`. Solver row `Stage('tool')`. |
| `cloth_bend_damping` | cloth | simulator | By name: `ops.reference('cloth_bend_damping', ...)` in `cloth/wiring/cloth_bend_damping.py:15`. Solver row `Stage('before')`. |
| `cloth_chamber_energy` | cloth | simulator | By name: `ops.reference('cloth_chamber_energy', ...)` in `cloth/wiring/cloth_chamber_energy.py:33`. Solver row `Stage('before')`. |
| `cloth_chamber_exchange` | cloth | simulator | By name: `ops.reference('cloth_chamber_exchange', ...)` in `cloth/wiring/cloth_chamber_exchange.py:19`. Solver row `Stage('before')`. |
| `cloth_cyclic_damage` | cloth | simulator | By name: `ops.reference('cloth_cyclic_damage', ...)` in `cloth/wiring/cloth_cyclic_damage.py:36`. Solver row `Stage('step', option='membrane')`. |
| `cloth_directional_bend` | cloth | simulator | By name: `ops.reference('cloth_directional_bend', ...)` in `cloth/wiring/cloth_directional_bend.py:18`. Solver row `Stage('step', option='bending')`. |
| `cloth_dissipation_heat` | cloth | simulator | By name: `ops.reference('cloth_dissipation_heat', ...)` in `cloth/wiring/cloth_dissipation_heat.py:20`. Solver row `Stage('after')`. |
| `cloth_edge_band` | cloth | simulator | By name: `ops.reference('cloth_edge_band', ...)` in `cloth/wiring/cloth_edge_band.py:16`. Solver row `Stage('before')`. |
| `cloth_evaporation` | cloth | simulator | By name: `ops.reference('cloth_evaporation', ...)` in `cloth/wiring/cloth_evaporation.py:20`. Solver row `Stage('after')`. |
| `cloth_forced_convection` | cloth | simulator | By name: `ops.reference('cloth_forced_convection', ...)` in `cloth/wiring/cloth_forced_convection.py:19`. Solver row `Stage('after')`. |
| `cloth_heat_diffusion` | cloth | simulator | By name: `ops.reference('cloth_heat_diffusion', ...)` in `cloth/wiring/cloth_heat_diffusion.py:17`. Solver row `Stage('after')`. |
| `cloth_hydrostatic` | cloth | simulator | By name: `ops.reference('cloth_hydrostatic', ...)` in `cloth/wiring/cloth_hydrostatic.py:16`. Solver row `Stage('before')`. |
| `cloth_laminate` | cloth | simulator | By name: `ops.reference('cloth_laminate', ...)` in `cloth/wiring/cloth_laminate.py:20`. Solver row `Stage('step', option='membrane')`. |
| `cloth_mass_load` | cloth | simulator | By name: `ops.reference('cloth_mass_load', ...)` in `cloth/wiring/cloth_mass_load.py:20`. Solver row `Stage('before')`. |
| `cloth_membrane_damping` | cloth | simulator | By name: `ops.reference('cloth_membrane_damping', ...)` in `cloth/wiring/cloth_membrane_damping.py:13`. Solver row `Stage('before')`. |
| `cloth_membrane_implicit` | cloth | simulator | By name: `ops.reference('cloth_membrane_implicit', ...)` in `cloth/wiring/cloth_membrane_implicit.py:30`. Solver row `Stage('step', option='integrator')`. |
| `cloth_mixed_seam_damage` | cloth | simulator | By name: `ops.reference('cloth_mixed_seam_damage', ...)` in `cloth/wiring/cloth_mixed_seam_damage.py:25`. Solver row `Stage('step', option='stitch')`. |
| `cloth_moisture_enthalpy` | cloth | simulator | By name: `ops.reference('cloth_moisture_enthalpy', ...)` in `cloth/wiring/cloth_moisture_enthalpy.py:21`. Solver row `Stage('after')`. |
| `cloth_moisture_mass` | cloth | simulator | By name: `ops.reference('cloth_moisture_mass', ...)` in `cloth/wiring/cloth_moisture_mass.py:28`. Solver row `Stage('before')`. |
| `cloth_moisture_transport` | cloth | simulator | By name: `ops.reference('cloth_moisture_transport', ...)` in `cloth/wiring/cloth_moisture_transport.py:23`. Solver row `Stage('before')`. |
| `cloth_orthotropic` | cloth | simulator | By name: `ops.reference('cloth_orthotropic', ...)` in `cloth/wiring/cloth_orthotropic.py:17`. Solver row `Stage('step', option='membrane')`. |
| `cloth_permeability` | cloth | simulator | By name: `ops.reference('cloth_permeability', ...)` in `cloth/wiring/cloth_permeability.py:27`. Solver row `Stage('before')`. |
| `cloth_plastic_heat` | cloth | simulator | By name: `ops.reference('cloth_plastic_heat', ...)` in `cloth/wiring/cloth_plastic_heat.py:20`. Solver row `Stage('after')`. |
| `cloth_plastic_metric` | cloth | simulator | By name: `ops.reference('cloth_plastic_metric', ...)` in `cloth/wiring/cloth_plastic_metric.py:19`. Solver row `Stage('step', option='membrane')`. |
| `cloth_porous_heat` | cloth | simulator | By name: `ops.reference('cloth_porous_heat', ...)` in `cloth/wiring/cloth_porous_heat.py:20`. Solver row `Stage('after')`. |
| `cloth_pressure` | cloth | simulator | By name: `ops.reference('cloth_pressure', ...)` in `cloth/wiring/cloth_pressure.py:15`. Solver row `Stage('before')`. |
| `cloth_prestress` | cloth | simulator | By name: `ops.reference('cloth_prestress', ...)` in `cloth/wiring/cloth_prestress.py:18`. Solver row `Stage('step', option='membrane')`. |
| `cloth_radiative_heat` | cloth | simulator | By name: `ops.reference('cloth_radiative_heat', ...)` in `cloth/wiring/cloth_radiative_heat.py:17`. Solver row `Stage('after')`. |
| `cloth_seam_friction_heat` | cloth | simulator | By name: `ops.reference('cloth_seam_friction_heat', ...)` in `cloth/wiring/cloth_seam_friction_heat.py:43`. Solver row `Stage('step', option='friction_heat')`. |
| `cloth_seam_heat` | cloth | simulator | By name: `ops.reference('cloth_seam_heat', ...)` in `cloth/wiring/cloth_seam_heat.py:18`. Solver row `Stage('after')`. |
| `cloth_seam_rotation` | cloth | simulator | By name: `ops.reference('cloth_seam_rotation', ...)` in `cloth/wiring/cloth_seam_rotation.py:20`. Solver row `Stage('before')`. |
| `cloth_seam_vent` | cloth | simulator | By name: `ops.reference('cloth_seam_vent', ...)` in `cloth/wiring/cloth_seam_vent.py:24`. Solver row `Stage('after')`. |
| `cloth_seam_water` | cloth | simulator | By name: `ops.reference('cloth_seam_water', ...)` in `cloth/wiring/cloth_seam_water.py:26`. Solver row `Stage('before')`. |
| `cloth_strain_limit` | cloth | simulator | By name: `ops.reference('cloth_strain_limit', ...)` in `cloth/wiring/cloth_strain_limit.py:18`. Solver row `Stage('after')`. |
| `cloth_tension_field` | cloth | simulator | Imported by `cloth_orthotropic`, which the Sim reaches. Solver row `Stage('step', option='membrane')`. |
| `cloth_thermal_bend` | cloth | simulator | By name: `ops.reference('cloth_thermal_bend', ...)` in `cloth/wiring/cloth_thermal_bend.py:23`. Solver row `Stage('step', option='bending')`. |
| `cloth_thermal_metric` | cloth | simulator | By name: `ops.reference('cloth_thermal_metric', ...)` in `cloth/wiring/cloth_thermal_metric.py:21`. Solver row `Stage('step', option='membrane')`. |
| `cloth_zip_seam` | cloth | simulator | By name: `ops.reference('cloth_zip_seam', ...)` in `cloth/wiring/cloth_zip_seam.py:21`. Solver row `Stage('before')`. |
| `closed_loop_resident` | constraint | chip | Imported by `supported_loop_step`, which the Sim reaches. Solver row `Stage('step', option='graph')`. |
| `constraint_contact_elliptic` | constraint | chip | `constraint_assemble` locates `f'constraint_{family}'` for every constraint family; solver row `Stage('step')`. |
| `constraint_contact_frictionless` | constraint | chip | `constraint_assemble` locates `f'constraint_{family}'` for every constraint family; solver row `Stage('step')`. |
| `constraint_contact_pyramidal` | constraint | chip | `constraint_assemble` locates `f'constraint_{family}'` for every constraint family; solver row `Stage('step')`. |
| `constraint_equality_joint` | constraint | simulator | `constraint_assemble` locates `f'constraint_{family}'` for every constraint family; solver row `Stage('step')`. |
| `constraint_equality_tendon` | constraint | simulator | `constraint_assemble` locates `f'constraint_{family}'` for every constraint family; solver row `Stage('step')`. |
| `constraint_limit_joint` | constraint | chip | `constraint_assemble` locates `f'constraint_{family}'` for every constraint family; solver row `Stage('step')`. |
| `constraint_limit_tendon` | constraint | chip | `constraint_assemble` locates `f'constraint_{family}'` for every constraint family; solver row `Stage('step')`. |
| `constraint_row_view` | constraint | simulator | By name: `ops.run('constraint_row_view', ...)` in `constraint/wiring/constraint_row_view.py:20`. Solver row `Stage('query')`. |
| `equality_violation` | constraint | reference | By name: `ops.reference('equality_violation', ...)` in `constraint/wiring/equality_violation.py:35`. Solver row `Stage('query')`. |
| `mixed_contact_dim_force` | constraint | simulator | By name: `ops.build('mixed_contact_dim_force', ...)` in `constraint/wiring/mixed_contact_dim_force.py:23`. Solver row `Stage('query')`. |
| `contact_adhesion_body_force` | contact | simulator | `_state.launch('contact_adhesion_body_force', ...)` in `contact/wiring/contact_adhesion_body_force.py`, the solver's `sim.query` row. |
| `contact_pair_events` | contact | simulator | By name: `ops.run('contact_pair_events', ...)` in `contact/wiring/contact_pair_events.py:46`. Solver row `Stage('query')`. |
| `contact_without_force_rows` | contact | simulator | `_state.launch('contact_without_force_rows', ...)` in `contact/wiring/contact_without_force_rows.py`, the solver's `sim.query` row. |
| `contact_wrench_view` | contact | simulator | By name: `ops.run('contact_wrench_view', ...)` in `contact/wiring/contact_wrench_view.py:109`. Solver row `Stage('query')`. |
| `double_contact_body_wrench` | contact | simulator | `_state.launch('double_contact_body_wrench', ...)` in `contact/wiring/double_contact_body_wrench.py`, the solver's `sim.query` row. |
| `material_response_rows` | contact | chip | Imported by `material_response_step`, which the Sim reaches. Solver row `Stage('step', option='material')`. |
| `narrowphase_box_box` | contact | chip | `contact_assemble` locates `f'narrowphase_{family}'` for every collision family of the model; solver row `Stage('step')`. |
| `narrowphase_capsule_capsule` | contact | simulator | `contact_assemble` locates `f'narrowphase_{family}'` for every collision family of the model; solver row `Stage('step')`. |
| `narrowphase_capsule_convex` | contact | simulator | `contact_assemble` locates `f'narrowphase_{family}'` for every collision family of the model; solver row `Stage('step')`. |
| `narrowphase_capsule_cylinder` | contact | chip | `contact_assemble` locates `f'narrowphase_{family}'` for every collision family of the model; solver row `Stage('step')`. |
| `narrowphase_capsule_ellipsoid` | contact | chip | `contact_assemble` locates `f'narrowphase_{family}'` for every collision family of the model; solver row `Stage('step')`. |
| `narrowphase_convex_convex` | contact | simulator | `contact_assemble` locates `f'narrowphase_{family}'` for every collision family of the model; solver row `Stage('step')`. |
| `narrowphase_cylinder_cylinder` | contact | simulator | `contact_assemble` locates `f'narrowphase_{family}'` for every collision family of the model; solver row `Stage('step')`. |
| `narrowphase_ellipsoid_cylinder` | contact | chip | `contact_assemble` locates `f'narrowphase_{family}'` for every collision family of the model; solver row `Stage('step')`. |
| `narrowphase_ellipsoid_ellipsoid` | contact | simulator | `contact_assemble` locates `f'narrowphase_{family}'` for every collision family of the model; solver row `Stage('step')`. |
| `narrowphase_hfield_capsule` | contact | simulator | `contact_assemble` locates `f'narrowphase_{family}'` for every collision family of the model; solver row `Stage('step')`. |
| `narrowphase_hfield_convex` | contact | simulator | `contact_assemble` locates `f'narrowphase_{family}'` for every collision family of the model; solver row `Stage('step')`. |
| `narrowphase_plane_capsule` | contact | chip | `contact_assemble` locates `f'narrowphase_{family}'` for every collision family of the model; solver row `Stage('step')`. |
| `narrowphase_plane_convex` | contact | simulator | `contact_assemble` locates `f'narrowphase_{family}'` for every collision family of the model; solver row `Stage('step')`. |
| `narrowphase_plane_cylinder` | contact | chip | Imported by `native_capsule_cylinder_pair`, which the Sim reaches. Solver row `Stage('step')`. |
| `narrowphase_sdf` | contact | chip | Imported by `narrowphase_cylinder_cylinder` (its reference is `narrowphase_sdf.reference.cylinder_cylinder`), `narrowphase_capsule_cylinder` and the ellipsoid families, which `contact_assemble` locates as `f'narrowphase_{family}'`. No layout family is named `sdf`. Solver row `Stage('step')`. |
| `narrowphase_sphere_capsule` | contact | chip | `contact_assemble` locates `f'narrowphase_{family}'` for every collision family of the model; solver row `Stage('step')`. |
| `narrowphase_sphere_cylinder` | contact | chip | `contact_assemble` locates `f'narrowphase_{family}'` for every collision family of the model; solver row `Stage('step')`. |
| `narrowphase_sphere_ellipsoid` | contact | simulator | `contact_assemble` locates `f'narrowphase_{family}'` for every collision family of the model; solver row `Stage('step')`. |
| `narrowphase_sphere_sphere` | contact | chip | `contact_assemble` locates `f'narrowphase_{family}'` for every collision family of the model; solver row `Stage('step')`. |
| `nonconvex_contacts` | contact | chip | `BINDING = replace(ASSEMBLY, segment='nonconvex_contacts')` in `contact/core/nonconvex_mesh/static.py`; solver option `nonconvex=True`. |
| `nonconvex_mesh` | contact | chip | By name: `ops.locate('nonconvex_mesh', ...)` in `contact/wiring/nonconvex_mesh.py:57`. Solver row `Stage('step', option='nonconvex')`. |
| `resident_contact_origin` | contact | simulator | `_state.launch('resident_contact_origin', ...)` in `contact/wiring/resident_contact_origin.py`, the solver's `sim.query` row. |
| `shape_query` | contact | chip | By name: `ops.locate('shape_query', ...)` in `contact/wiring/shape_query.py:23`. Solver row `Stage('query')`. |
| `sphere_ellipsoid_candidates` | contact | chip | forwarded load from narrowphase_sphere_ellipsoid, seven_family_dispatch. |
| `sphere_ellipsoid_native_deep` | contact | chip | imported by `sphere_ellipsoid_candidates`, which the contact step reaches. |
| `cable_fem_attachment` | coupling | simulator | By name: `ops.run('cable_fem_attachment', ...)` in `coupling/wiring/cable_fem_attachment.py:40`. Solver row `Stage('before')`. |
| `cable_rigid_heat` | coupling | simulator | By name: `ops.run('cable_rigid_heat', ...)` in `coupling/wiring/cable_rigid_heat.py:82`. Solver row `Stage('after')`. |
| `cable_rigid_slider` | coupling | simulator | By name: `ops.reference('cable_rigid_slider', ...)` in `coupling/wiring/cable_rigid_slider.py:41`. Solver row `Stage('step', option='slider')`. |
| `cloth_cable_coupling` | coupling | simulator | By name: `ops.run('cloth_cable_coupling', ...)` in `coupling/wiring/cloth_cable_coupling.py:35`. Solver row `Stage('before')`. |
| `cloth_cable_eyelet` | coupling | simulator | By name: `ops.run('cloth_cable_eyelet', ...)` in `coupling/wiring/cloth_cable_eyelet.py:50`. Solver row `Stage('before')`. |
| `cloth_cable_heat` | coupling | simulator | By name: `ops.run('cloth_cable_heat', ...)` in `coupling/wiring/cloth_cable_heat.py:28`. Solver row `Stage('after')`. |
| `cloth_coupling_shard` | coupling | reference | By name: `ops.locate('cloth_coupling_shard', ...)` in `coupling/wiring/cloth_coupling_shard.py:37`. Solver row `Stage('tool')`. |
| `cloth_rigid_heat` | coupling | simulator | By name: `ops.run('cloth_rigid_heat', ...)` in `coupling/wiring/cloth_rigid_heat.py:28`. Solver row `Stage('after')`. |
| `fem_cable_heat` | coupling | simulator | By name: `ops.run('fem_cable_heat', ...)` in `coupling/wiring/fem_cable_heat.py:31`. Solver row `Stage('after')`. |
| `fem_cloth_coupling` | coupling | simulator | By name: `ops.run('fem_cloth_coupling', ...)` in `coupling/wiring/fem_cloth_coupling.py:61`. Solver row `Stage('before')`. |
| `fem_cloth_heat` | coupling | simulator | By name: `ops.run('fem_cloth_heat', ...)` in `coupling/wiring/fem_cloth_heat.py:11`. Solver row `Stage('after')`. |
| `fem_coupling_shard` | coupling | reference | By name: `ops.locate('fem_coupling_shard', ...)` in `coupling/wiring/fem_coupling_shard.py:30`. Solver row `Stage('tool')`. |
| `fem_pbd_binding` | coupling | simulator | By name: `ops.run('fem_pbd_binding', ...)` in `coupling/wiring/fem_pbd_binding.py:43`. Solver row `Stage('after')`. |
| `fem_pbd_heat` | coupling | simulator | By name: `ops.run('fem_pbd_heat', ...)` in `coupling/wiring/fem_pbd_heat.py:40`. Solver row `Stage('after')`. |
| `fem_rigid_heat` | coupling | simulator | By name: `ops.run('fem_rigid_heat', ...)` in `coupling/wiring/fem_rigid_heat.py:27`. Solver row `Stage('after')`. |
| `mpm_cable_body` | coupling | simulator | By name: `ops.run('mpm_cable_body', ...)` in `coupling/wiring/mpm_cable_body.py:54`. Solver row `Stage('step', option='links')`. |
| `mpm_cable_exchange` | coupling | simulator | By name: `ops.run('mpm_cable_exchange', ...)` in `coupling/wiring/mpm_cable_exchange.py:54`. Solver row `Stage('before')`. |
| `mpm_cable_heat` | coupling | simulator | By name: `ops.run('mpm_cable_heat', ...)` in `coupling/wiring/mpm_cable_heat.py:60`. Solver row `Stage('after')`. |
| `mpm_cloth_body` | coupling | simulator | By name: `ops.run('mpm_cloth_body', ...)` in `coupling/wiring/mpm_cloth_body.py:53`. Solver row `Stage('step', option='links')`. |
| `mpm_cloth_exchange` | coupling | simulator | By name: `ops.run('mpm_cloth_exchange', ...)` in `coupling/wiring/mpm_cloth_exchange.py:33`. Solver row `Stage('before')`. |
| `mpm_cloth_heat` | coupling | simulator | By name: `ops.entry('mpm_cloth_heat', ...)` in `coupling/wiring/mpm_cloth_heat.py:31`. Solver row `Stage('after')`. |
| `mpm_coupling_shard` | coupling | reference | By name: `ops.locate('mpm_coupling_shard', ...)` in `coupling/wiring/mpm_coupling_shard.py:49`. Solver row `Stage('tool')`. |
| `mpm_fem_coupling` | coupling | reference | By name: `ops.run('mpm_fem_coupling', ...)` in `coupling/wiring/mpm_fem_coupling.py:39`. Solver row `Stage('before')`. |
| `mpm_fem_heat_exchange` | coupling | reference | By name: `ops.run('mpm_fem_heat_exchange', ...)` in `coupling/wiring/mpm_fem_heat_exchange.py:54`. Solver row `Stage('after')`. |
| `mpm_fem_surface_heat` | coupling | simulator | By name: `ops.run('mpm_fem_surface_heat', ...)` in `coupling/wiring/mpm_fem_surface_heat.py:38`. Solver row `Stage('after')`. |
| `mpm_pbd_exchange` | coupling | reference | By name: `ops.run('mpm_pbd_exchange', ...)` in `coupling/wiring/mpm_pbd_exchange.py:59`. Solver row `Stage('before')`. |
| `mpm_pbd_heat` | coupling | simulator | By name: `ops.run('mpm_pbd_heat', ...)` in `coupling/wiring/mpm_pbd_heat.py:58`. Solver row `Stage('after')`. |
| `mpm_rigid_restore` | coupling | reference | By name: `ops.locate('mpm_rigid_restore', ...)` in `coupling/wiring/mpm_rigid_restore.py:58`. Solver row `Stage('tool')`. |
| `mpm_sph_heat` | coupling | simulator | By name: `ops.run('mpm_sph_heat', ...)` in `coupling/wiring/mpm_sph_heat.py:34`. Solver row `Stage('after')`. |
| `pbd_fem_interface` | coupling | simulator | By name: `ops.run('pbd_fem_interface', ...)` in `coupling/wiring/pbd_fem_interface.py:125`. Solver row `Stage('after')`. |
| `pbd_rigid_heat` | coupling | simulator | By name: `ops.run('pbd_rigid_heat', ...)` in `coupling/wiring/pbd_rigid_heat.py:57`. Solver row `Stage('after')`. |
| `rigid_cloth_cable_heat` | coupling | simulator | By name: `ops.run('rigid_cloth_cable_heat', ...)` in `coupling/wiring/rigid_cloth_cable_heat.py:74`. Solver row `Stage('after')`. |
| `rigid_cloth_cable_joint` | coupling | simulator | By name: `ops.run('rigid_cloth_cable_joint', ...)` in `coupling/wiring/rigid_cloth_cable_joint.py:60`. Solver row `Stage('before')`. |
| `rigid_fem_cable_joint` | coupling | simulator | By name: `ops.run('rigid_fem_cable_joint', ...)` in `coupling/wiring/rigid_fem_cable_joint.py:104`. Solver row `Stage('before')`. |
| `sph_cable_body` | coupling | simulator | By name: `ops.run('sph_cable_body', ...)` in `coupling/wiring/sph_cable_body.py:57`. Solver row `Stage('step', option='links')`. |
| `sph_cable_exchange` | coupling | simulator | By name: `ops.run('sph_cable_exchange', ...)` in `coupling/wiring/sph_cable_exchange.py:31`. Solver row `Stage('before')`. |
| `sph_cable_heat` | coupling | simulator | By name: `ops.run('sph_cable_heat', ...)` in `coupling/wiring/sph_cable_heat.py:26`. Solver row `Stage('after')`. |
| `sph_cloth_body` | coupling | simulator | By name: `ops.run('sph_cloth_body', ...)` in `coupling/wiring/sph_cloth_body.py:58`. Solver row `Stage('step', option='links')`. |
| `sph_cloth_cable_step` | coupling | simulator | By name: `ops.run('sph_cloth_cable_step', ...)` in `coupling/wiring/sph_cloth_cable_step.py:41`. Solver row `Stage('before')`. |
| `sph_cloth_coupling` | coupling | simulator | By name: `ops.run('sph_cloth_coupling', ...)` in `coupling/wiring/sph_cloth_coupling.py:50`. Solver row `Stage('step', option='links')`. |
| `sph_cloth_heat` | coupling | simulator | By name: `ops.run('sph_cloth_heat', ...)` in `coupling/wiring/sph_cloth_heat.py:30`. Solver row `Stage('after')`. |
| `sph_cloth_pressure` | coupling | simulator | By name: `ops.run('sph_cloth_pressure', ...)` in `coupling/wiring/sph_cloth_pressure.py:25`. Solver row `Stage('before')`. |
| `sph_fem_body` | coupling | simulator | By name: `ops.run('sph_fem_body', ...)` in `coupling/wiring/sph_fem_body.py:50`. Solver row `Stage('step', option='links')`. |
| `sph_fem_coupling` | coupling | simulator | By name: `ops.run('sph_fem_coupling', ...)` in `coupling/wiring/sph_fem_coupling.py:75`. Solver row `Stage('step', option='links')`. |
| `sph_fem_heat_exchange` | coupling | reference | By name: `ops.run('sph_fem_heat_exchange', ...)` in `coupling/wiring/sph_fem_heat_exchange.py:37`. Solver row `Stage('after')`. |
| `sph_fem_permeation` | coupling | simulator | By name: `ops.run('sph_fem_permeation', ...)` in `coupling/wiring/sph_fem_permeation.py:54`. Solver row `Stage('after')`. |
| `sph_fem_wall` | coupling | simulator | By name: `ops.run('sph_fem_wall', ...)` in `coupling/wiring/sph_fem_wall.py:33`. Solver row `Stage('step', option='variant')`. |
| `sph_mpm_body` | coupling | simulator | By name: `ops.run('sph_mpm_body', ...)` in `coupling/wiring/sph_mpm_body.py:53`. Solver row `Stage('step', option='links')`. |
| `sph_mpm_drag` | coupling | reference | By name: `ops.run('sph_mpm_drag', ...)` in `coupling/wiring/sph_mpm_drag.py:33`. Solver row `Stage('before')`. |
| `sph_mpm_heat_exchange` | coupling | reference | By name: `ops.run('sph_mpm_heat_exchange', ...)` in `coupling/wiring/sph_mpm_heat_exchange.py:52`. Solver row `Stage('after')`. |
| `sph_pbd_exchange` | coupling | simulator | By name: `ops.run('sph_pbd_exchange', ...)` in `coupling/wiring/sph_pbd_exchange.py:61`. Solver row `Stage('step', option='links')`. |
| `sph_pbd_heat` | coupling | simulator | By name: `ops.run('sph_pbd_heat', ...)` in `coupling/wiring/sph_pbd_heat.py:24`. Solver row `Stage('after')`. |
| `sph_porous_cloth` | coupling | simulator | By name: `ops.run('sph_porous_cloth', ...)` in `coupling/wiring/sph_porous_cloth.py:26`. Solver row `Stage('after')`. |
| `sph_rigid_heat` | coupling | simulator | By name: `ops.run('sph_rigid_heat', ...)` in `coupling/wiring/sph_rigid_heat.py:39`. Solver row `Stage('after')`. |
| `wet_cloth_cable` | coupling | simulator | By name: `ops.run('wet_cloth_cable', ...)` in `coupling/wiring/wet_cloth_cable.py:37`. Solver row `Stage('before')`. |
| `fem_active_fiber` | fem | simulator | By name: `ops.run('fem_active_fiber', ...)` in `fem/wiring/fem_active_fiber.py:25`. Solver row `Stage('before')`. |
| `fem_aniso_conduction` | fem | simulator | By name: `ops.run('fem_aniso_conduction', ...)` in `fem/wiring/fem_aniso_conduction.py:9`. Solver row `Stage('after')`. |
| `fem_budgeted_substeps` | fem | simulator | By name: `ops.run('fem_budgeted_substeps', ...)` in `fem/wiring/fem_budgeted_substeps.py:16`. Solver row `Stage('step', option='advance')`. |
| `fem_cavity_pressure` | fem | simulator | By name: `ops.run('fem_cavity_pressure', ...)` in `fem/wiring/fem_cavity_pressure.py:8`. Solver row `Stage('before')`. |
| `fem_chamber_heat` | fem | simulator | By name: `ops.run('fem_chamber_heat', ...)` in `fem/wiring/fem_chamber_heat.py:18`. Solver row `Stage('after')`. |
| `fem_consistent_damping` | fem | simulator | By name: `ops.run('fem_consistent_damping', ...)` in `fem/wiring/fem_consistent_damping.py:23`. Solver row `Stage('step', option='nodal')`. |
| `fem_consistent_mass` | fem | simulator | Imported by `fem_consistent_damping`, which the Sim reaches. Solver row `Stage('standalone')`. |
| `fem_creep` | fem | simulator | `partial(ops.run, 'fem_creep', ...)` in `fem/wiring/fem_creep.py`, the solver's `stress` option. |
| `fem_creep_consistent` | fem | simulator | `partial(ops.run, 'fem_creep_consistent', ...)` in `fem/wiring/fem_creep_consistent.py`, the solver's `advance` option. |
| `fem_damping_heat` | fem | simulator | By name: `ops.run('fem_damping_heat', ...)` in `fem/wiring/fem_damping_heat.py:10`. Solver row `Stage('after')`. |
| `fem_directional_expansion` | fem | simulator | By name: `ops.run('fem_directional_expansion', ...)` in `fem/wiring/fem_directional_expansion.py:11`. Solver row `Stage('step', option='stress')`. |
| `fem_fiber` | fem | simulator | By name: `ops.run('fem_fiber', ...)` in `fem/wiring/fem_fiber.py:13`. Solver row `Stage('before')`. |
| `fem_foundation` | fem | simulator | By name: `ops.run('fem_foundation', ...)` in `fem/wiring/fem_foundation.py:8`. Solver row `Stage('before')`. |
| `fem_heat_step_budget` | fem | simulator | By name: `ops.run('fem_heat_step_budget', ...)` in `fem/wiring/fem_heat_step_budget.py:19`. Solver row `Stage('query')`. |
| `fem_heat_transfer` | fem | simulator | By name: `ops.run('fem_heat_transfer', ...)` in `fem/wiring/fem_heat_transfer.py:10`. Solver row `Stage('after')`. |
| `fem_hydrostatic_face` | fem | simulator | By name: `ops.run('fem_hydrostatic_face', ...)` in `fem/wiring/fem_hydrostatic_face.py:9`. Solver row `Stage('before')`. |
| `fem_implicit_heat` | fem | simulator | By name: `ops.run('fem_implicit_heat', ...)` in `fem/wiring/fem_implicit_heat.py:12`. Solver row `Stage('after')`. |
| `fem_interface_heat` | fem | simulator | By name: `ops.reference('fem_interface_heat', ...)` in `fem/wiring/fem_interface_heat.py:24`. Solver row `Stage('after')`. |
| `fem_interface_tie` | fem | simulator | By name: `ops.run('fem_interface_tie', ...)` in `fem/wiring/fem_interface_tie.py:47`. Solver row `Stage('before')`. |
| `fem_linear_implicit` | fem | simulator | By name: `ops.reference('fem_linear_implicit', ...)` in `fem/wiring/fem_linear_implicit.py:13`. Solver row `Stage('step', option='advance')`. |
| `fem_mixed_pressure` | fem | simulator | `partial(ops.run, 'fem_mixed_pressure', ...)` in `fem/wiring/fem_mixed_pressure.py`, the solver's `advance` option. |
| `fem_nonlinear_step` | fem | simulator | By name: `ops.run('fem_nonlinear_step', ...)` in `fem/wiring/fem_nonlinear_step.py:10`. Solver row `Stage('step', option='advance')`. |
| `fem_open_interface_heat` | fem | simulator | By name: `ops.reference('fem_open_interface_heat', ...)` in `fem/wiring/fem_open_interface_heat.py:17`. Solver row `Stage('after')`. |
| `fem_phase_enthalpy` | fem | simulator | By name: `ops.reference('fem_phase_enthalpy', ...)` in `fem/wiring/fem_phase_enthalpy.py:15`. Solver row `Stage('after')`. |
| `fem_plastic_heat` | fem | simulator | By name: `ops.run('fem_plastic_heat', ...)` in `fem/wiring/fem_plastic_heat.py:27`. Solver row `Stage('after')`. |
| `fem_prescribed_motion` | fem | simulator | By name: `ops.run('fem_prescribed_motion', ...)` in `fem/wiring/fem_prescribed_motion.py:17`. Solver row `Stage('step', option='nodal')`. |
| `fem_pressure_tangent` | fem | simulator | By name: `ops.run('fem_pressure_tangent', ...)` in `fem/wiring/fem_pressure_tangent.py:9`. Solver row `Stage('before')`. |
| `fem_prestrain` | fem | simulator | By name: `ops.run('fem_prestrain', ...)` in `fem/wiring/fem_prestrain.py:11`. Solver row `Stage('step', option='stress')`. |
| `fem_rayleigh_loss` | fem | simulator | By name: `ops.run('fem_rayleigh_loss', ...)` in `fem/wiring/fem_rayleigh_loss.py:17`. Solver row `Stage('before')`. |
| `fem_region_pressure` | fem | simulator | By name: `ops.run('fem_region_pressure', ...)` in `fem/wiring/fem_region_pressure.py:16`. Solver row `Stage('before')`. |
| `fem_relaxation_heat` | fem | simulator | By name: `ops.run('fem_relaxation_heat', ...)` in `fem/wiring/fem_relaxation_heat.py:39`. Solver row `Stage('after')`. |
| `fem_rotating_frame` | fem | simulator | By name: `ops.run('fem_rotating_frame', ...)` in `fem/wiring/fem_rotating_frame.py:8`. Solver row `Stage('before')`. |
| `fem_stable_step` | fem | simulator | By name: `ops.run('fem_stable_step', ...)` in `fem/wiring/fem_stable_step.py:19`. Solver row `Stage('query')`. |
| `fem_stress_recovery` | fem | simulator | By name: `ops.run('fem_stress_recovery', ...)` in `fem/wiring/fem_stress_recovery.py:55`. Solver row `Stage('query')`. |
| `fem_surface_convection` | fem | simulator | By name: `ops.run('fem_surface_convection', ...)` in `fem/wiring/fem_surface_convection.py:9`. Solver row `Stage('after')`. |
| `fem_surface_drag` | fem | simulator | By name: `ops.run('fem_surface_drag', ...)` in `fem/wiring/fem_surface_drag.py:7`. Solver row `Stage('before')`. |
| `fem_surface_energy` | fem | simulator | By name: `ops.run('fem_surface_energy', ...)` in `fem/wiring/fem_surface_energy.py:7`. Solver row `Stage('before')`. |
| `fem_surface_load` | fem | simulator | By name: `ops.run('fem_surface_load', ...)` in `fem/wiring/fem_surface_load.py:10`. Solver row `Stage('before')`. |
| `fem_surface_radiation` | fem | simulator | By name: `ops.run('fem_surface_radiation', ...)` in `fem/wiring/fem_surface_radiation.py:9`. Solver row `Stage('after')`. |
| `fem_tangent_action` | fem | simulator | Imported by `fem_nonlinear_step`, which the Sim reaches. Solver row `Stage('standalone')`. |
| `fem_thermal_boundary` | fem | simulator | By name: `ops.run('fem_thermal_boundary', ...)` in `fem/wiring/fem_thermal_boundary.py:10`. Solver row `Stage('after')`. |
| `fem_thermal_clock` | fem | simulator | By name: `ops.run('fem_thermal_clock', ...)` in `fem/wiring/fem_thermal_clock.py:36`. Solver row `Stage('step', option='advance')`. |
| `fem_thermal_creep` | fem | simulator | `partial(ops.run, 'fem_thermal_creep', ...)` in `fem/wiring/fem_thermal_creep.py`, the solver's `stress` option. |
| `fem_thermal_strain` | fem | simulator | By name: `ops.run('fem_thermal_strain', ...)` in `fem/wiring/fem_thermal_strain.py:11`. Solver row `Stage('step', option='stress')`. |
| `fem_thermoelastic_work` | fem | simulator | By name: `ops.run('fem_thermoelastic_work', ...)` in `fem/wiring/fem_thermoelastic_work.py:12`. Solver row `Stage('after')`. |
| `fem_volume_heat` | fem | simulator | By name: `ops.run('fem_volume_heat', ...)` in `fem/wiring/fem_volume_heat.py:22`. Solver row `Stage('after')`. |
| `body_mass_redistribution` | io | simulator | Used by `ns.randomize` (`randomize.py`), the Options a Sim attaches (`sim.attach(ns.randomize.Options(...))`). |
| `environment_randomization` | io | reference | Used by `ns.reset` (`reset.py`), the policies `sim.reset(env_ids, policy=...)` runs. |
| `free_body_randomization` | io | simulator | Used by `ns.reset` (`reset.py`), the policies `sim.reset(env_ids, policy=...)` runs. |
| `joint_reset_sample` | io | simulator | Used by `ns.reset` (`reset.py`), the policies `sim.reset(env_ids, policy=...)` runs. |
| `payload_randomization` | io | simulator | Used by `ns.randomize` (`randomize.py`), the Options a Sim attaches (`sim.attach(ns.randomize.Options(...))`). |
| `randomization_restart` | io | reference | Used by `ns.randomize` (`randomize.py`), the Options a Sim attaches (`sim.attach(ns.randomize.Options(...))`). |
| `randomize_com_entry` | io | chip | Imported by `step_randomization`, which the Sim reaches. |
| `randomize_contact_material` | io | chip | Imported by `randomize_step`, which the Sim reaches. |
| `randomize_inertia` | io | chip | Imported by `randomize_step`, which the Sim reaches. |
| `randomize_material_entry` | io | chip | Imported by `step_randomization`, which the Sim reaches. |
| `reset_state_bank` | io | simulator | Used by `ns.reset` (`reset.py`), the policies `sim.reset(env_ids, policy=...)` runs. |
| `rigid_scene_reset` | io | simulator | Used by `ns.reset` (`reset.py`), the policies `sim.reset(env_ids, policy=...)` runs. |
| `step_randomization` | io | chip | Imported by `randomize_step_adapter`, which the Sim reaches. |
| `body_drag_view` | rigid | simulator | By name: `ops.run('body_drag_view', ...)` in `rigid/wiring/body_drag_view.py:23`. Solver row `Stage('before')`. |
| `correlated_external_load` | rigid | simulator | By name: `ops.reference('correlated_external_load', ...)` in `rigid/wiring/correlated_external_load.py:27`. Solver row `Stage('before')`. |
| `disturbance_envelope` | rigid | simulator | By name: `ops.run('disturbance_envelope', ...)` in `rigid/wiring/disturbance_envelope.py:21`. Solver row `Stage('before')`. |
| `disturbance_event` | rigid | simulator | By name: `ops.reference('disturbance_event', ...)` in `rigid/wiring/disturbance_event.py:19`. Solver row `Stage('before')`. |
| `impulse_envelope` | rigid | simulator | By name: `ops.reference('impulse_envelope', ...)` in `rigid/wiring/impulse_envelope.py:50`. Solver row `Stage('before')`. |
| `inverse` | rigid | chip | By name: `ops.run('inverse', ...)` in `rigid/wiring/inverse.py:49`. Solver row `Stage('query')`. |
| `noninertial_frame_load` | rigid | simulator | By name: `ops.run('noninertial_frame_load', ...)` in `rigid/wiring/noninertial_frame_load.py:29`. Solver row `Stage('before')`. |
| `spatial_load_regions` | rigid | simulator | By name: `ops.run('spatial_load_regions', ...)` in `rigid/wiring/spatial_load_regions.py:36`. Solver row `Stage('before')`. |
| `subtree_vel` | rigid | chip | `segment('subtree_vel', 'velocity')` in `runtime/plan.py` (subtree velocity sensors); the launcher locates it by name. |
| `task_constrained_response` | rigid | simulator | By name: `ops.run('task_constrained_response', ...)` in `rigid/wiring/task_constrained_response.py:35`. Solver row `Stage('query')`. |
| `task_effective_mass` | rigid | simulator | By name: `ops.run('task_effective_mass', ...)` in `rigid/wiring/task_effective_mass.py:31`. Solver row `Stage('query')`. |
| `cone_step_resident` | runtime | simulator | Imported by `cone_step`, which the Sim reaches. |
| `sph_cloud_remap` | sph | simulator | By name: `ops.reference('sph_cloud_remap', ...)` in `sph/wiring/sph_cloud_remap.py:59`; `ops.reference('sph_cloud_remap', ...)` in `sph/wiring/sph_visco_remap.py:54`. Solver row `Stage('tool')`. |
| `sph_component_tracking` | sph | simulator | By name: `ops.reference('sph_component_tracking', ...)` in `sph/wiring/sph_component_tracking.py:29`. Solver row `Stage('query')`. |
| `sph_compression_loss` | sph | simulator | By name: `ops.reference('sph_compression_loss', ...)` in `sph/wiring/sph_compression_loss.py:35`. Solver row `Stage('before')`. |
| `sph_diffusive_interface` | sph | simulator | By name: `ops.reference('sph_diffusive_interface', ...)` in `sph/wiring/sph_diffusive_interface.py:29`. Solver row `Stage('after')`. |
| `sph_double_diffusion` | sph | simulator | By name: `ops.reference('sph_double_diffusion', ...)` in `sph/wiring/sph_double_diffusion.py:41`. Solver row `Stage('after')`. |
| `sph_enthalpy_phase` | sph | simulator | By name: `ops.reference('sph_enthalpy_phase', ...)` in `sph/wiring/sph_enthalpy_phase.py:29`. Solver row `Stage('after')`. |
| `sph_field_probes` | sph | simulator | By name: `ops.reference('sph_field_probes', ...)` in `sph/wiring/sph_field_probes.py:26`. Solver row `Stage('query')`. |
| `sph_flux_control` | sph | simulator | By name: `ops.reference('sph_flux_control', ...)` in `sph/wiring/sph_flux_control.py:48`. Solver row `Stage('tool')`. |
| `sph_gradient_correction` | sph | simulator | Imported by `sph_visco_remap`, `sph_viscoelastic_history`, which the Sim reaches. Solver row `Stage('standalone')`. |
| `sph_heat_transport` | sph | simulator | By name: `ops.reference('sph_heat_transport', ...)` in `sph/wiring/sph_heat_transport.py:30`. Solver row `Stage('after')`. |
| `sph_implicit_heat` | sph | simulator | By name: `ops.reference('sph_implicit_heat', ...)` in `sph/wiring/sph_implicit_heat.py:30`. Solver row `Stage('after')`. |
| `sph_moving_wall_heat` | sph | simulator | By name: `ops.reference('sph_moving_wall_heat', ...)` in `sph/wiring/sph_moving_wall_heat.py:42`. Solver row `Stage('after')`. |
| `sph_multiphase` | sph | simulator | By name: `ops.reference('sph_multiphase', ...)` in `sph/wiring/sph_multiphase.py:23`. Solver row `Stage('before')`. |
| `sph_multiscale_probe` | sph | simulator | By name: `ops.reference('sph_multiscale_probe', ...)` in `sph/wiring/sph_multiscale_probe.py:38`. Solver row `Stage('query')`. |
| `sph_open_boundary` | sph | simulator | By name: `'sph_open_boundary'` passed on in `sph/wiring/sph_open_boundary.py:160`. Solver row `Stage('after')`. |
| `sph_open_enthalpy` | sph | simulator | `sph_open_boundary.run('sph_open_enthalpy', ...)` in `sph/wiring/sph_open_enthalpy.py` (solver row `Stage('after')`). |
| `sph_particle_shift` | sph | simulator | By name: `ops.reference('sph_particle_shift', ...)` in `sph/wiring/sph_particle_shift.py:32`. Solver row `Stage('after')`. |
| `sph_periodic_remap` | sph | simulator | By name: `ops.reference('sph_periodic_remap', ...)` in `sph/wiring/sph_periodic_remap.py:34`. Solver row `Stage('tool')`. |
| `sph_periodic_transport` | sph | simulator | By name: `ops.reference('sph_periodic_transport', ...)` in `sph/wiring/sph_periodic_transport.py:34`. Solver row `Stage('after')`. |
| `sph_phase_transfer` | sph | simulator | By name: `ops.reference('sph_phase_transfer', ...)` in `sph/wiring/sph_phase_transfer.py:23`. Solver row `Stage('after')`. |
| `sph_scalar_transport` | sph | simulator | By name: `ops.reference('sph_scalar_transport', ...)` in `sph/wiring/sph_scalar_transport.py:24`. Solver row `Stage('after')`. |
| `sph_section_flux` | sph | simulator | By name: `ops.reference('sph_section_flux', ...)` in `sph/wiring/sph_section_flux.py:48`. Solver row `Stage('query')`. |
| `sph_solutal_buoyancy` | sph | simulator | By name: `ops.reference('sph_solutal_buoyancy', ...)` in `sph/wiring/sph_solutal_buoyancy.py:33`. Solver row `Stage('after')`. |
| `sph_solutal_capillary` | sph | simulator | By name: `ops.reference('sph_solutal_capillary', ...)` in `sph/wiring/sph_solutal_capillary.py:29`. Solver row `Stage('after')`. |
| `sph_species_heat` | sph | simulator | By name: `ops.reference('sph_species_heat', ...)` in `sph/wiring/sph_species_heat.py:27`. Solver row `Stage('after')`. |
| `sph_step_budget` | sph | simulator | By name: `ops.reference('sph_step_budget', ...)` in `sph/wiring/sph_step_budget.py:45`. Solver row `Stage('query')`. |
| `sph_surface_evaporation` | sph | simulator | By name: `ops.reference('sph_surface_evaporation', ...)` in `sph/wiring/sph_surface_evaporation.py:64`. Solver row `Stage('after')`. |
| `sph_surface_exchange` | sph | simulator | By name: `ops.reference('sph_surface_exchange', ...)` in `sph/wiring/sph_surface_exchange.py:50`. Solver row `Stage('after')`. |
| `sph_surface_tension` | sph | simulator | By name: `ops.reference('sph_surface_tension', ...)` in `sph/wiring/sph_particle_shift.py:31`; `ops.reference('sph_surface_tension', ...)` in `sph/wiring/sph_surface_tension.py:24`. Solver row `Stage('before')`. |
| `sph_tensor_conduction` | sph | simulator | By name: `ops.reference('sph_tensor_conduction', ...)` in `sph/wiring/sph_tensor_conduction.py:25`. Solver row `Stage('after')`. |
| `sph_thermal_buoyancy` | sph | simulator | By name: `ops.reference('sph_thermal_buoyancy', ...)` in `sph/wiring/sph_thermal_buoyancy.py:23`. Solver row `Stage('before')`. |
| `sph_thermal_resample` | sph | simulator | By name: `ops.reference('sph_thermal_resample', ...)` in `sph/wiring/sph_thermal_resample.py:47`. Solver row `Stage('tool')`. |
| `sph_thermocapillary` | sph | simulator | By name: `ops.reference('sph_thermocapillary', ...)` in `sph/wiring/sph_thermocapillary.py:24`. Solver row `Stage('before')`. |
| `sph_visco_remap` | sph | simulator | By name: `ops.reference('sph_visco_remap', ...)` in `sph/wiring/sph_visco_remap.py:55`. Solver row `Stage('tool')`. |
| `sph_viscoelastic_history` | sph | simulator | By name: `ops.reference('sph_viscoelastic_history', ...)` in `sph/wiring/sph_viscoelastic_history.py:34`. Solver row `Stage('before')`. |
| `sph_viscous_heat` | sph | simulator | By name: `ops.reference('sph_viscous_heat', ...)` in `sph/wiring/sph_viscous_heat.py:27`. Solver row `Stage('before')`. |
| `sph_vorticity` | sph | simulator | By name: `ops.reference('sph_vorticity', ...)` in `sph/wiring/sph_vorticity.py:24`. Solver row `Stage('before')`. |
| `sph_wall_adsorption` | sph | simulator | By name: `ops.reference('sph_wall_adsorption', ...)` in `sph/wiring/sph_wall_adsorption.py:27`. Solver row `Stage('after')`. |
| `sph_wetting` | sph | simulator | By name: `ops.reference('sph_wetting', ...)` in `sph/wiring/sph_wetting.py:36`. Solver row `Stage('before')`. |

## b: standalone utility (39)

| Operator | Topic | Status | Evidence |
|---|---|---|---|
| `contact_candidate_identity` | contact | reference | Solver row `Stage('standalone')`: static candidate codes and slot-to-pair lookup of resident contact plans; no step stage. |
| `contact_candidate_provenance` | contact | reference | Solver row `Stage('standalone')`: traces the slots of a finished assembly back to their narrowphase candidates (diagnostic). |
| `contact_pair_inputs` | contact | reference | Solver row `Stage('standalone')`: model-only gather indices for resident narrowphase inputs; no step stage. |
| `contact_record_unpack` | contact | simulator | Solver row `Stage('standalone')`: restores dense contact record order from fixed slots for interchange; the Sim never builds that order. |
| `mixed_contact_groups` | contact | simulator | Solver row `Stage('standalone')`: imports packed external contact groups into the slot banks for interchange; the Sim never builds packed groups. |
| `backend_control_cycle` | envs | chip | Host code the caller uses with GymBatch, JointBackend or envs.Scene; none of the three entry modules imports it. Used by: `backend_control_window`, `backend_scene_publication`, `checkpoint_control_phase`. Tests: 4. |
| `backend_control_window` | envs | reference | Host code the caller uses with GymBatch, JointBackend or envs.Scene; none of the three entry modules imports it. Used by: nothing. Tests: 1. |
| `backend_resume_validation` | envs | reference | Host code the caller uses with GymBatch, JointBackend or envs.Scene; none of the three entry modules imports it. Used by: nothing. Tests: 1. |
| `backend_scene_observation` | envs | chip | Host code the caller uses with GymBatch, JointBackend or envs.Scene; none of the three entry modules imports it. Used by: `backend_scene_publication`. Tests: 5. |
| `backend_scene_publication` | envs | chip | Host code the caller uses with GymBatch, JointBackend or envs.Scene; none of the three entry modules imports it. Used by: nothing. Tests: 4. |
| `backend_step_extension` | envs | chip | Host code the caller uses with GymBatch, JointBackend or envs.Scene; none of the three entry modules imports it. Used by: nothing. Tests: 3. Wraps a JointBackend. |
| `batch_action_addresses` | envs | reference | Host code the caller uses with GymBatch, JointBackend or envs.Scene; none of the three entry modules imports it. Used by: nothing. Tests: 1. |
| `checkpoint_control_phase` | envs | reference | Host code the caller uses with GymBatch, JointBackend or envs.Scene; none of the three entry modules imports it. Used by: nothing. Tests: 1. |
| `checkpoint_episode_payload` | envs | reference | Host code the caller uses with GymBatch, JointBackend or envs.Scene; none of the three entry modules imports it. Used by: nothing. Tests: 1. |
| `control_checkpoint` | envs | reference | Host code the caller uses with GymBatch, JointBackend or envs.Scene; none of the three entry modules imports it. Used by: `checkpoint_control_phase`. Tests: 2. |
| `control_episode_boundary` | envs | reference | Host code the caller uses with GymBatch, JointBackend or envs.Scene; none of the three entry modules imports it. Used by: nothing. Tests: 1. |
| `gym_actuator_binding` | envs | reference | Host code the caller uses with GymBatch, JointBackend or envs.Scene; none of the three entry modules imports it. Used by: `batch_action_addresses`. Tests: 3. |
| `gym_episode_events` | envs | chip | Host code the caller uses with GymBatch, JointBackend or envs.Scene; none of the three entry modules imports it. Used by: `checkpoint_episode_payload`. Tests: 4. |
| `gym_episode_transition` | envs | chip | Host code the caller uses with GymBatch, JointBackend or envs.Scene; none of the three entry modules imports it. Used by: nothing. Tests: 2. |
| `gym_step_extension` | envs | chip | Host code the caller uses with GymBatch, JointBackend or envs.Scene; none of the three entry modules imports it. Used by: `backend_step_extension`, `scene_step_extension`. Tests: 10. Wraps a GymBatch with post-integration batch views; opt-in by construction. |
| `gym_terminal_observation` | envs | chip | Host code the caller uses with GymBatch, JointBackend or envs.Scene; none of the three entry modules imports it. Used by: nothing. Tests: 2. Overlaps `GymBatch.step`, which builds `info['final_observation']` itself. |
| `gym_transition_binding` | envs | chip | Host code the caller uses with GymBatch, JointBackend or envs.Scene; none of the three entry modules imports it. Used by: `checkpoint_episode_payload`. Tests: 2. |
| `interface_control_outcome` | envs | reference | Host code the caller uses with GymBatch, JointBackend or envs.Scene; none of the three entry modules imports it. Used by: nothing. Tests: 1. Wiring it as a GymBatch `frame_skip` option needs a decision: whether `max_episode_steps` counts control or physics steps, and the state of rows that end mid-period. |
| `interface_scene_index` | envs | reference | Host code the caller uses with GymBatch, JointBackend or envs.Scene; none of the three entry modules imports it. Used by: nothing. Tests: 1. |
| `interface_step_identity` | envs | chip | Host code the caller uses with GymBatch, JointBackend or envs.Scene; none of the three entry modules imports it. Used by: nothing. Tests: 3. |
| `scene_command_batch` | envs | chip | Host code the caller uses with GymBatch, JointBackend or envs.Scene; none of the three entry modules imports it. Used by: `scene_step_extension`. Tests: 2. |
| `scene_control_transaction` | envs | chip | Host code the caller uses with GymBatch, JointBackend or envs.Scene; none of the three entry modules imports it. Used by: `batch_action_addresses`. Tests: 3. |
| `scene_entity_binding` | envs | chip | Host code the caller uses with GymBatch, JointBackend or envs.Scene; none of the three entry modules imports it. Used by: `batch_action_addresses`, `scene_control_transaction`. Tests: 4. |
| `scene_entity_snapshot` | envs | chip | Host code the caller uses with GymBatch, JointBackend or envs.Scene; none of the three entry modules imports it. Used by: nothing. Tests: 2. |
| `scene_step_extension` | envs | chip | Host code the caller uses with GymBatch, JointBackend or envs.Scene; none of the three entry modules imports it. Used by: nothing. Tests: 4. Wraps an envs.Scene. |
| `archive_schema` | io | reference | Host utility: describe, fingerprint and compare an archive's Data layout. `ns.save` / `ns.load` check compatibility with `archive_model_compat` and `state_archive`, which do not call it. Its own test only. |
| `environment_clone` | io | simulator | `Sim.clone` copies rows with `state_branch` (`sim.py`, `Sim.clone`), not with this unit. It adds per-field inherit / reset-from-template policies and generation counters that `Sim.clone` does not offer. Wiring needs an API decision: `Sim.clone(..., inherit=, reset=, template=)`. |
| `rk4_external_inputs` | rigid | reference | Solver row `Stage('standalone')`: RK4 schedule description (which stage reads which protected input); not a step stage. Checked by its tests. |
| `rk4_stage_refresh` | rigid | reference | Solver row `Stage('standalone')`: RK4 schedule description (field versions of the four evaluations); not a step stage. |
| `smooth_force_sources` | rigid | reference | Solver row `Stage('standalone')`: description of the force inputs summed into `qfrc_smooth`; not a step stage. |
| `tendon_path_index` | rigid | reference | Solver row `Stage('standalone')`: tendon port description; not a step stage. |
| `resident_linesearch_args` | runtime | reference | Building block of `linesearch_resident` (which imports it); the solver table lists `linesearch_resident` as `Stage('standalone')`, so the Sim reaches neither. Runs with its standalone user only. |
| `resident_rk4_effects` | runtime | reference | Building block of `rk4_stage_refresh` (which imports it), a standalone RK4 schedule description (b, rigid). The Sim reaches neither. |
| `render_delta_exchange` | runtime | simulator | Standalone kernel: no module of the package names it; only its own test (`tests/runtime/sync/test_render_delta_exchange.py`). Call it with `ns.ops.run`. |

## c: feature not reachable from Sim (7)

| Operator | Topic | Status | Evidence |
|---|---|---|---|
| `usd_analytic_shapes` | io | reference | Not reachable: `ns.usd.compile` reads Cube, Sphere and Cylinder itself (`usd_step_extension._SHAPES`) and refuses Capsule. Wiring needs: compile capsules (and composed scale) through this reader, with tests against the current three shapes so they do not change. |
| `usd_collision_groups` | io | reference | Not reachable: `ns.usd.compile` refuses `PhysicsCollisionGroup` prims (unsupported prim type). Wiring needs: accept the group prim and its collection properties in the compile parser, turn filtered geometry pairs into body-pair contact excludes (refuse a body pair that is only partly filtered), and handle sublayers (this reader takes one self-contained layer). |
| `usd_joint_drives` | io | reference | Not reachable: `ns.usd.compile` refuses any joint schema other than `PhysicsLimitAPI` (`usd_step_extension._joint`), drives included. Wiring needs: emit one actuator per drive (position and velocity targets, stiffness, damping, force limit in SI units) and a decision on how a drive with both targets maps to controls. |
| `usd_mesh_mass` | io | reference | Not reachable: rigid compile skips plain Mesh prims, so there is no mesh collider to give mass to. Wiring needs Mesh colliders in `ns.usd.compile` first; this unit then gives their mass and inertia. |
| `usd_mesh_topology` | io | reference | Not reachable. `ns.usd.meshes` reads Mesh prims with `usda_mesh`, which refuses non-triangle faces; this reader triangulates simple planar polygons with a face map. Wiring needs a decision to switch `ns.usd.meshes` (cloth input) to it, with tests that triangle meshes read the same. |
| `usd_physics_materials` | io | reference | Not reachable: materials are bound to Mesh prims, which rigid compile skips. Wiring needs Mesh colliders in compile, then friction / restitution per geom from the bound material. |
| `usd_regular_terrain` | io | reference | Not reachable. Wiring needs `ns.usd.compile` to turn a regular triangle grid Mesh into a height-field geom (today the rigid scene skips Mesh prims). |

## d: dead or duplicate (2)

| Operator | Topic | Status | Evidence |
|---|---|---|---|
| `resident_contact_overflow` | contact | simulator | Solver row `Stage('standalone')` says it: the step commits contact counts and overflow inside `contact_compact`, so this separate commit has no caller in the package (its own test only). Kept; not deleted. |
| `usd_mass_properties` | io | reference | Overlaps compile: `ns.usd.compile` reads the same authored `physics:mass`, `centerOfMass`, `diagonalInertia`, `principalAxes` itself (`usd_step_extension._MASS`) and composes bodies with `usd_compound_mass` (wired). No caller. Kept; not deleted. |
