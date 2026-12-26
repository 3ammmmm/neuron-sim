"""PBD options and solver handle: the model-local position-based dynamics advance.

``Options(plan, position, velocity, acceleration, inv_mass, valid, families)`` binds the node and
constraint-family inputs of a ``Plan`` at the simulation timestep. The plan's ``mode`` (``mixed``,
``distance``, ``compliant``, ``frame`` or ``batch``) selects which advance runs inside the step.
``sim.solver('pbd')`` reads the step state by name, changes the family masks, the per-environment
enable mask and the schedule, and resets environments.

``Options(terms=...)`` switches on the operators of ``OPERATORS`` marked ``before``, ``after`` or
``reset``; ``sim.query(name, ...)`` and ``sim.tool(name, ...)`` run the rows marked ``query`` and
``tool``. Their host glue is in ``neuron_sim.pbd.wiring``. A row names a PBD field as
``state.pbd_<field>``, the name the step extension declares; ``Solver.read`` accepts both forms.

An ``after`` term that moves nodes acts as one more constraint of the step just taken: it starts from
the positions at the start of the step, its prediction lands on the advance's projected positions,
it projects its own constraint from there and recovers velocities over the whole step. With
``Plan(mode='compliant', substeps>1)`` it acts after the last substep. Several such terms run in the
order ``terms`` gives. A term that carries state from step to step (rest lengths, hinge history,
previous angles) or reads a per-step input (stress, temperature) takes it from ``Options(carried=...)``;
the step extension declares each such field and ``Solver.write`` changes it between steps.

Terms that can be switched on (``after``): ``pbd_anchor_budget``, ``pbd_axial_creep``,
``pbd_axial_relaxation``, ``pbd_bilayer_curvature``, ``pbd_chamber_valves``, ``pbd_crease_strip``,
``pbd_distance_plastic``, ``pbd_gas_cavity``, ``pbd_goal_motion``, ``pbd_guide_ring``,
``pbd_hinge_plastic``, ``pbd_material_anchor_path``, ``pbd_membrane_plasticity``, ``pbd_reel_chain``,
``pbd_region_twist``, ``pbd_surface_growth``, ``pbd_surface_slider``, ``pbd_thermal_strain``,
``pbd_volume_relaxation``, ``pbd_zip_front``. Terms that carry no state and take everything but the
step state from their ``ops.Use`` constants (``after``): curves, paths and links
``pbd_arc_transmission``, ``pbd_chain_curvature``, ``pbd_curve_length``, ``pbd_curve_stitch``,
``pbd_path_ratio``, ``pbd_pulley_chain``, ``pbd_rail_slider``, ``pbd_slack_pool``, ``pbd_strain_limit``,
``pbd_vector_angle_limits``, ``pbd_orientation_barrier``; surfaces and hinges ``pbd_dihedral``,
``pbd_isometric_bend``, ``pbd_face_orientation``, ``pbd_shear``, ``pbd_surface_fiber``,
``pbd_weave_lock``, ``pbd_woven_response``, ``pbd_triangle_conformal``, ``pbd_layer_thickness``,
``pbd_surface_bind``, ``pbd_hanging_nodes``; tetrahedra ``pbd_tet_shear``, ``pbd_tet_fiber_strain``,
``pbd_transverse_contraction``, ``pbd_principal_limits``; volumes and chambers ``pbd_region_volume``,
``pbd_surface_volume``, ``pbd_open_chamber``, ``pbd_connected_chambers``, ``pbd_volume_ratio``,
``pbd_volume_smoothing``, ``pbd_volume_step``; clusters and regions ``pbd_shape_matching``,
``pbd_cluster_distance``, ``pbd_cluster_gyration``, ``pbd_cluster_joint``, ``pbd_cluster_targets``,
``pbd_inertia_shape``, ``pbd_local_modes``, ``pbd_overlap_clusters``, ``pbd_region_centroid``,
``pbd_region_gap``; frames and boundaries ``pbd_orientation_anchor``, ``pbd_frame_alignment``,
``pbd_moving_boundary``. Terms that change only the recovered velocities (``after``):
``pbd_cluster_damping``, ``pbd_directional_damping``, ``pbd_momentum_restore``,
``pbd_velocity_tangent``. Terms that change the nodes or links themselves and then
take the continued step (``after``): ``pbd_chain_collapse`` (removes chain nodes), ``pbd_edge_refine``
(splits runtime edges at new nodes), ``pbd_edge_flip`` (flips surface edges), ``pbd_mass_ports``,
``pbd_mass_transfer`` and ``pbd_travelling_mass`` (move mass in, out of or between nodes); they
write the step state's inverse masses and node masks. Terms that run before the step (``before``):
``pbd_piston_chamber`` (gas pressure loads become the step's acceleration input) and
``pbd_release_energy`` (released links settle their stored energy; ``Plan(mode='frame')`` only).

``Options(advance=name, advance_inputs={...})`` replaces the projection of the plan's mode with
another operator (the ``step`` rows that name ``advance``); ``advance_inputs`` are its constants and
the state it carries from step to step is in ``Options(carried=...)``. Mode ``mixed``:
``pbd_colored_step`` and ``pbd_color_balance`` (rigid distance and area rows in graph-color order),
``pbd_mixed_step`` (rigid distance, tetrahedron volume and cosine bending sweeps), ``pbd_multirate``
(distance and volume groups on their own clocks). Modes ``distance`` and ``compliant``:
``pbd_region_iterations`` (a scan budget spent on the worst regions first), ``pbd_dynamic_topology``
and ``pbd_dynamic_coloring`` (a runtime edge set). Mode ``frame``: ``pbd_compliance_switch``
(per-row material switch policies over the frame history). Not available on trainium.

Tools (``sim.tool(name, ...)``): ``pbd_restart`` returns the checkpoint of the last committed step, or,
given ``snapshot=``, binds the next step from one; ``pbd_scene_layout`` builds the constraint tables of
a mesh for a ``Plan``; ``pbd_shard_layout(groups, G=1)`` gives the row transfers between the batch and
core shards.
"""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType

import numpy as np

from neuron_sim import ops
from neuron_sim.errors import InvalidTypeError, OptionsError
from neuron_sim.pbd.core import pbd_step_state as ports
from neuron_sim.pbd.core import step_pbd
from neuron_sim.pbd.core.pbd_step_state import Plan
from neuron_sim.pbd.wiring import (pbd_anchor_budget, pbd_arc_transmission, pbd_axial_creep, pbd_axial_relaxation,
                                   pbd_bilayer_curvature, pbd_chain_collapse, pbd_chain_curvature, pbd_chamber_valves,
                                   pbd_cluster_damping, pbd_cluster_distance, pbd_cluster_gyration, pbd_cluster_joint,
                                   pbd_cluster_targets, pbd_color_balance, pbd_colored_step, pbd_compliance_switch,
                                   pbd_connected_chambers, pbd_crease_strip, pbd_curve_length, pbd_curve_stitch,
                                   pbd_dihedral, pbd_directional_damping, pbd_distance_plastic, pbd_dynamic_coloring,
                                   pbd_dynamic_topology, pbd_edge_flip, pbd_edge_refine, pbd_face_orientation,
                                   pbd_frame_alignment, pbd_gas_cavity, pbd_goal_motion, pbd_guide_ring,
                                   pbd_hanging_nodes, pbd_hinge_plastic, pbd_inertia_shape, pbd_isometric_bend,
                                   pbd_layer_thickness, pbd_local_modes, pbd_mass_ports, pbd_mass_transfer,
                                   pbd_material_anchor_path, pbd_membrane_plasticity, pbd_mixed_step,
                                   pbd_momentum_restore, pbd_moving_boundary, pbd_multirate, pbd_open_chamber,
                                   pbd_orientation_anchor, pbd_orientation_barrier, pbd_overlap_clusters,
                                   pbd_path_ratio, pbd_piston_chamber, pbd_principal_limits, pbd_pulley_chain,
                                   pbd_rail_slider, pbd_reel_chain, pbd_region_centroid, pbd_region_gap,
                                   pbd_region_iterations, pbd_region_twist, pbd_region_volume, pbd_release_energy,
                                   pbd_restart, pbd_scene_layout, pbd_shape_matching, pbd_shard_layout, pbd_shear,
                                   pbd_slack_pool, pbd_strain_limit, pbd_surface_bind, pbd_surface_fiber,
                                   pbd_surface_growth, pbd_surface_slider, pbd_surface_volume, pbd_tet_fiber_strain,
                                   pbd_tet_shear, pbd_thermal_strain, pbd_transverse_contraction, pbd_travelling_mass,
                                   pbd_triangle_conformal, pbd_vector_angle_limits, pbd_velocity_tangent,
                                   pbd_volume_ratio, pbd_volume_relaxation, pbd_volume_smoothing, pbd_volume_step,
                                   pbd_weave_lock, pbd_woven_response, pbd_zip_front)
from neuron_sim.runtime import attach, step_extension
from neuron_sim.runtime.attach import Attachment, Stage
from neuron_sim.runtime.layout import FieldSpec, field_shapes
from neuron_sim.runtime.plan import Implementation

__all__ = ['OPERATORS', 'Options', 'Plan', 'Solver']

_CONTINUED = MappingProxyType({
    'timestep': 'state.pbd_timestep', 'position': 'state.pbd_position',
    'original_position': 'state.pbd_original_position', 'velocity': 'state.pbd_velocity',
    'inv_mass': 'state.pbd_inv_mass', 'valid': 'state.pbd_valid', 'enabled': 'state.pbd_enabled', 'device': 'device',
})
_NODES = MappingProxyType({
    'position': 'state.pbd_position', 'velocity': 'state.pbd_velocity', 'inv_mass': 'state.pbd_inv_mass',
    'valid': 'state.pbd_valid', 'enabled': 'state.pbd_enabled', 'device': 'device',
})
_MOVED = MappingProxyType({'position': 'state.pbd_position', 'velocity': 'state.pbd_velocity'})
_SPED = MappingProxyType({'velocity': 'state.pbd_velocity'})
_MASSES = MappingProxyType({'inv_mass': 'state.pbd_inv_mass', 'fixed': 'state.pbd_fixed',
                            'dynamic': 'state.pbd_dynamic'})
_JOINED = MappingProxyType({**_MASSES, 'valid': 'state.pbd_valid'})
_CARRIED = MappingProxyType({
    'pbd_anchor_budget': ('anchor_balance', 'anchor_previous', 'anchor_current'),
    'pbd_axial_creep': ('creep_rest_length', 'creep_accumulated', 'creep_stress'),
    'pbd_axial_relaxation': ('relaxation_history',),
    'pbd_bilayer_curvature': ('bilayer_rest_angle', 'bilayer_temperature'),
    'pbd_chain_collapse': ('collapse_rest_length', 'collapse_compliance', 'collapse_multiplier', 'collapse_requests'),
    'pbd_chamber_valves': ('chamber_inventory', 'valve_opening'),
    'pbd_compliance_switch': ('switch_compliance', 'switch_policy'),
    'pbd_crease_strip': ('crease_angle', 'crease_angle_valid'),
    'pbd_distance_plastic': ('plastic_rest_length',),
    'pbd_dynamic_coloring': pbd_dynamic_topology.EDGES + pbd_dynamic_topology.HISTORY,
    'pbd_dynamic_topology': pbd_dynamic_topology.EDGES + pbd_dynamic_topology.HISTORY,
    'pbd_edge_flip': ('flip_triangles', 'flip_requests', 'flip_history_id', 'flip_history_endpoints',
                      'flip_history_multiplier'),
    'pbd_edge_refine': pbd_dynamic_topology.EDGES + pbd_dynamic_topology.HISTORY + (
        'refine_parent', 'refine_ratio', 'refine_share', 'refine_child_id', 'refine_enabled'),
    'pbd_gas_cavity': ('gas_internal_energy',),
    'pbd_goal_motion': ('goal_previous_pose', 'goal_current_pose'),
    'pbd_guide_ring': ('ring_cursor', 'ring_normal'),
    'pbd_hinge_plastic': ('hinge_active', 'hinge_angle', 'hinge_rest_angle'),
    'pbd_mass_ports': ('port_mass', 'port_multiplier', 'port_history_valid', 'port_timestep', 'port_request',
                       'port_inflow_velocity'),
    'pbd_mass_transfer': ('transfer_mass', 'transfer_requested', 'transfer_history_inv_mass',
                          'transfer_history_valid', 'transfer_history_multiplier'),
    'pbd_material_anchor_path': ('anchor_path_time', 'anchor_path_target', 'anchor_path_target_velocity'),
    'pbd_membrane_plasticity': ('membrane_rest', 'membrane_dissipation', 'membrane_failed'),
    'pbd_multirate': ('rate_tick', 'rate_elapsed', *pbd_multirate.HISTORY),
    'pbd_piston_chamber': ('piston_position', 'piston_stroke', 'piston_internal_energy', 'piston_next_stroke',
                           'piston_acceleration'),
    'pbd_reel_chain': ('reel_available_length', 'reel_speed'),
    'pbd_region_iterations': ('region_budget',),
    'pbd_region_twist': ('twist_angle', 'twist_angle_valid'),
    'pbd_release_energy': ('release_released', 'release_request'),
    'pbd_surface_growth': ('growth_material', 'growth_effective_time'),
    'pbd_surface_slider': ('slider_face', 'slider_weights'),
    'pbd_thermal_strain': ('plastic_rest_length', 'thermal_temperature'),
    'pbd_travelling_mass': ('travel_mass', 'travel_arc_length', 'travel_load_mass', 'travel_load_valid',
                            'travel_history_nodes', 'travel_history_shares'),
    'pbd_volume_relaxation': ('relaxation_material_volume',),
    'pbd_zip_front': ('zip_endpoints', 'zip_weights', 'zip_closure', 'zip_multiplier', 'zip_front'),
})
_PRODUCED = MappingProxyType({
    'pbd_color_balance': ('color_solved', 'color_executions'),
    'pbd_colored_step': ('color_solved',),
    'pbd_dynamic_coloring': ('edge_count', 'edge_colors'),
    'pbd_dynamic_topology': ('edge_count', 'edge_offsets', 'edge_incident'),
    'pbd_region_iterations': ('region_schedule', 'region_rounds'),
})
_VOLUME = ('volume_endpoints', 'volume_rest', 'volume_compliance', 'volume_id', 'volume_valid')
_VARIANTS = MappingProxyType({
    'pbd_color_balance': (pbd_color_balance.advance, ('mixed',), ('colors', 'iterations', 'workload', 'batch_count'),
                          ()),
    'pbd_colored_step': (pbd_colored_step.advance, ('mixed',), ('colors', 'iterations'), ()),
    'pbd_compliance_switch': (pbd_compliance_switch.advance, ('frame',), (), ()),
    'pbd_dynamic_coloring': (pbd_dynamic_coloring.advance, ('distance', 'compliant'), ('color_budget',), ()),
    'pbd_dynamic_topology': (pbd_dynamic_topology.advance, ('distance', 'compliant'), (), ()),
    'pbd_mixed_step': (pbd_mixed_step.advance, ('mixed',), ('iterations', 'volume_endpoints', *pbd_mixed_step.VOLUME),
                       ()),
    'pbd_multirate': (pbd_multirate.advance, ('mixed',), ('iterations', 'period', 'phase'), _VOLUME),
    'pbd_region_iterations': (pbd_region_iterations.advance, ('distance', 'compliant'),
                              ('region_id', 'region_weight', 'min_rounds'), ('tolerance',)),
})
_ABSENT = MappingProxyType({
    'pbd_color_balance': ('angle',), 'pbd_colored_step': ('angle',), 'pbd_mixed_step': ('area',),
    'pbd_multirate': ('angle', 'area'), 'pbd_dynamic_coloring': ('distance',), 'pbd_dynamic_topology': ('distance',),
})
_HARD = MappingProxyType({
    'pbd_color_balance': ('distance', 'area'), 'pbd_colored_step': ('distance', 'area'),
    'pbd_mixed_step': ('distance', 'angle'),
})

OPERATORS = {
    'pbd_batch_state': Stage('step', option='plan', value="Plan(mode='batch')"),
    'pbd_compliant_step': Stage('step', option='plan', value="Plan(mode='compliant')"),
    'pbd_correction_gather': Stage('step', option='plan', value="Plan(mode='distance')"),
    'pbd_distance': Stage('step', option='plan', value="Plan(mode='distance')"),
    'pbd_distance_step': Stage('step', option='plan', value="Plan(mode='distance')"),
    'pbd_frame_history': Stage('step', option='plan', value="Plan(mode='frame') or Plan(mode='batch')"),
    'pbd_gather_corrections': Stage('step', option='plan', value="Plan(mode='distance')"),
    'pbd_mixed_schedule': Stage('step', option='plan', value="Plan(mode='mixed')"),
    'pbd_predict': Stage('step'),
    'pbd_resident': Stage('step'),
    'pbd_step_entry': Stage('step'),
    'pbd_step_state': Stage('step'),
    'pbd_variable_history': Stage('step', option='plan', value="Plan(mode='batch')"),
    'pbd_velocity_recovery': Stage('step'),
    'step_pbd': Stage('step'),
    'pbd_anchor_budget': Stage(
        'after',
        reads={**_CONTINUED, 'balance': 'state.pbd_anchor_balance', 'previous_anchor': 'state.pbd_anchor_previous',
               'current_anchor': 'state.pbd_anchor_current'},
        writes={**_MOVED, 'balance': 'state.pbd_anchor_balance', 'previous_anchor': 'state.pbd_anchor_previous'},
        constants=('bindings', 'compliance', 'constraint_valid', 'capacity', 'recovery'),
        entry=pbd_anchor_budget.entry),
    'pbd_angle_step': Stage(
        'standalone', reason='the PBD advance reuses only its angle gradients, never its whole step'),
    'pbd_arc_transmission': Stage(
        'after', reads=_CONTINUED, writes=_MOVED,
        constants=('ratio', 'target', 'compliance', 'paths', 'section_valid', 'constraint_valid', 'iterations'),
        entry=pbd_arc_transmission.run),
    'pbd_area_step': Stage(
        'standalone', reason='the PBD advance reuses only its gradient and prediction helpers, never its whole step'),
    'pbd_axial_creep': Stage(
        'after',
        reads={**_CONTINUED, 'rest_length': 'state.pbd_creep_rest_length',
               'accumulated_creep': 'state.pbd_creep_accumulated', 'stress': 'state.pbd_creep_stress'},
        writes={**_MOVED, 'rest_length': 'state.pbd_creep_rest_length',
                'accumulated_creep': 'state.pbd_creep_accumulated'},
        constants=('original_length', 'compliance', 'endpoints', 'constraint_valid', 'iterations', 'material_id',
                   'threshold', 'creep_time', 'min_ratio', 'max_ratio'),
        entry=pbd_axial_creep.entry),
    'pbd_axial_relaxation': Stage(
        'after', reads={**_CONTINUED, 'history': 'state.pbd_relaxation_history'},
        writes={**_MOVED, 'history': 'state.pbd_relaxation_history'},
        constants=('rest_length', 'equilibrium_stiffness', 'branch_stiffness', 'relaxation_time', 'endpoints',
                   'constraint_valid', 'iterations'),
        entry=pbd_axial_relaxation.entry),
    'pbd_bilayer_curvature': Stage(
        'after',
        reads={**_CONTINUED, 'temperature': 'state.pbd_bilayer_temperature',
               'rest_angle': 'state.pbd_bilayer_rest_angle'},
        writes=_MOVED,
        constants=('reference_temperature', 'expansion', 'thickness', 'dual_length', 'compliance', 'hinges',
                   'constraint_valid', 'iterations'),
        entry=pbd_bilayer_curvature.entry),
    'pbd_chain_collapse': Stage(
        'after',
        reads={**_CONTINUED, 'rest_length': 'state.pbd_collapse_rest_length',
               'compliance': 'state.pbd_collapse_compliance', 'multiplier': 'state.pbd_collapse_multiplier',
               'requests': 'state.pbd_collapse_requests'},
        writes={**_MOVED, **_JOINED, 'rest_length': 'state.pbd_collapse_rest_length',
                'compliance': 'state.pbd_collapse_compliance', 'multiplier': 'state.pbd_collapse_multiplier',
                'requests': 'state.pbd_collapse_requests'},
        constants=('chains', 'iterations'),
        entry=pbd_chain_collapse.entry),
    'pbd_chain_curvature': Stage(
        'after', reads=_CONTINUED, writes=_MOVED,
        constants=('target_curvature', 'reference_length', 'compliance', 'chain', 'closed', 'constraint_valid',
                   'iterations'),
        entry=pbd_chain_curvature.run),
    'pbd_chamber_valves': Stage(
        'after',
        reads={**_CONTINUED, 'inventory': 'state.pbd_chamber_inventory', 'opening': 'state.pbd_valve_opening'},
        writes={**_MOVED, 'inventory': 'state.pbd_chamber_inventory'},
        constants=('external_pressure', 'triangles', 'face_chamber', 'valves', 'conductance', 'one_way'),
        entry=pbd_chamber_valves.entry),
    'pbd_cluster_damping': Stage(
        'after', reads=_NODES, writes=_SPED,
        constants=('fixed_mass', 'membership', 'damping'),
        entry=pbd_cluster_damping.run),
    'pbd_cluster_distance': Stage(
        'after', reads=_CONTINUED, writes=_MOVED,
        constants=('fixed_mass', 'membership', 'lower', 'upper', 'compliance', 'iterations'),
        entry=pbd_cluster_distance.run),
    'pbd_cluster_gyration': Stage(
        'after', reads=_CONTINUED, writes=_MOVED,
        constants=('fixed_mass', 'membership', 'lower', 'upper', 'compliance', 'iterations'),
        entry=pbd_cluster_gyration.run),
    'pbd_cluster_joint': Stage(
        'after', reads=_CONTINUED, writes=_MOVED,
        constants=('fixed_mass', 'rest_position', 'membership', 'local_anchor', 'reference_direction', 'compliance',
                   'iterations'),
        entry=pbd_cluster_joint.run),
    'pbd_cluster_targets': Stage(
        'after', reads=_CONTINUED, writes=_MOVED,
        constants=('fixed_mass', 'membership', 'barycentric', 'target', 'weights', 'compliance', 'target_valid',
                   'iterations'),
        entry=pbd_cluster_targets.run),
    'pbd_color_balance': Stage('step', option='advance', value='pbd_color_balance'),
    'pbd_colored_step': Stage('step', option='advance', value='pbd_colored_step'),
    'pbd_compliance_switch': Stage('step', option='advance', value='pbd_compliance_switch'),
    'pbd_connected_chambers': Stage(
        'after', reads=_CONTINUED, writes=_MOVED,
        constants=('reference_volume', 'coefficient', 'external_pressure', 'compliance', 'triangles', 'face_region',
                   'region_group', 'constraint_valid', 'iterations'),
        entry=pbd_connected_chambers.run),
    'pbd_crease_strip': Stage(
        'after',
        reads={**_CONTINUED, 'angle': 'state.pbd_crease_angle', 'angle_valid': 'state.pbd_crease_angle_valid'},
        writes={**_MOVED, 'angle': 'state.pbd_crease_angle', 'angle_valid': 'state.pbd_crease_angle_valid'},
        constants=('width', 'target_turn', 'compliance', 'hinges', 'constraint_valid', 'iterations'),
        entry=pbd_crease_strip.entry),
    'pbd_curve_length': Stage(
        'after', reads=_CONTINUED, writes=_MOVED,
        constants=('rest_length', 'compliance', 'chains', 'closed', 'constraint_valid', 'iterations'),
        entry=pbd_curve_length.run),
    'pbd_curve_stitch': Stage(
        'after', reads=_CONTINUED, writes=_MOVED,
        constants=('reference_position', 'curve_a', 'curve_b', 'coordinate', 'compliance', 'constraint_valid',
                   'iterations'),
        entry=pbd_curve_stitch.run),
    'pbd_dihedral': Stage(
        'after', reads=_CONTINUED, writes=_MOVED,
        constants=('rest_angle', 'hinges', 'constraint_valid', 'iterations'),
        entry=pbd_dihedral.run),
    'pbd_directional_damping': Stage(
        'after', reads=_NODES, writes=_SPED,
        constants=('endpoints', 'constraint_valid', 'damping', 'iterations'),
        entry=pbd_directional_damping.run),
    'pbd_distance_plastic': Stage(
        'after', reads={**_CONTINUED, 'rest_length': 'state.pbd_plastic_rest_length'},
        writes={**_MOVED, 'rest_length': 'state.pbd_plastic_rest_length'},
        constants=('original_length', 'compression', 'stretch', 'flow_rate', 'min_ratio', 'max_ratio', 'compliance',
                   'endpoints', 'constraint_valid', 'iterations'),
        entry=pbd_distance_plastic.entry),
    'pbd_dynamic_coloring': Stage('step', option='advance', value='pbd_dynamic_coloring'),
    'pbd_dynamic_topology': Stage('step', option='advance', value='pbd_dynamic_topology'),
    'pbd_edge_flip': Stage(
        'after',
        reads={**_CONTINUED, 'triangles': 'state.pbd_flip_triangles', 'requests': 'state.pbd_flip_requests',
               'history_id': 'state.pbd_flip_history_id', 'history_endpoints': 'state.pbd_flip_history_endpoints',
               'history_multiplier': 'state.pbd_flip_history_multiplier'},
        writes={**_MOVED, 'triangles': 'state.pbd_flip_triangles', 'requests': 'state.pbd_flip_requests',
                'history_id': 'state.pbd_flip_history_id', 'history_endpoints': 'state.pbd_flip_history_endpoints',
                'history_multiplier': 'state.pbd_flip_history_multiplier'},
        constants=('material', 'compliance', 'face_valid'),
        entry=pbd_edge_flip.entry),
    'pbd_edge_refine': Stage(
        'after',
        reads={**_CONTINUED, 'endpoints': 'state.pbd_edge_endpoints', 'edge_id': 'state.pbd_edge_id',
               'rest_length': 'state.pbd_edge_rest', 'compliance': 'state.pbd_edge_compliance',
               'constraint_valid': 'state.pbd_edge_valid', 'history_id': 'state.pbd_edge_history_id',
               'history_endpoints': 'state.pbd_edge_history_endpoints',
               'history_multiplier': 'state.pbd_edge_history_multiplier', 'parent_slot': 'state.pbd_refine_parent',
               'ratio': 'state.pbd_refine_ratio', 'mass_share': 'state.pbd_refine_share',
               'child_id': 'state.pbd_refine_child_id', 'request_enabled': 'state.pbd_refine_enabled'},
        writes={**_MOVED, **_JOINED, 'endpoints': 'state.pbd_edge_endpoints', 'edge_id': 'state.pbd_edge_id',
                'rest_length': 'state.pbd_edge_rest', 'compliance': 'state.pbd_edge_compliance',
                'constraint_valid': 'state.pbd_edge_valid', 'history_id': 'state.pbd_edge_history_id',
                'history_endpoints': 'state.pbd_edge_history_endpoints',
                'history_multiplier': 'state.pbd_edge_history_multiplier',
                'request_enabled': 'state.pbd_refine_enabled'},
        entry=pbd_edge_refine.entry),
    'pbd_face_orientation': Stage(
        'after', reads=_CONTINUED, writes=_MOVED,
        constants=('reference_normal', 'min_area', 'compliance', 'triangles', 'constraint_valid', 'iterations'),
        entry=pbd_face_orientation.run),
    'pbd_frame_alignment': Stage(
        'after', reads=_CONTINUED, writes=_MOVED,
        constants=('nodes', 'weights', 'target_frame', 'locked', 'constraint_valid', 'iterations'),
        entry=pbd_frame_alignment.run),
    'pbd_gas_cavity': Stage(
        'after', reads={**_CONTINUED, 'internal_energy': 'state.pbd_gas_internal_energy'},
        writes={**_MOVED, 'internal_energy': 'state.pbd_gas_internal_energy'},
        constants=('triangles', 'face_cavity', 'gas_mass', 'specific_heat', 'gamma', 'external_pressure',
                   'cavity_valid', 'rest_length', 'compliance', 'endpoints', 'constraint_valid', 'iterations'),
        entry=pbd_gas_cavity.entry),
    'pbd_goal_motion': Stage(
        'after',
        reads={**_CONTINUED, 'previous_pose': 'state.pbd_goal_previous_pose',
               'current_pose': 'state.pbd_goal_current_pose'},
        writes={**_MOVED, 'previous_pose': 'state.pbd_goal_previous_pose'},
        constants=('reference', 'bindings', 'weights', 'compliance', 'constraint_valid', 'iterations', 'substeps'),
        entry=pbd_goal_motion.entry),
    'pbd_guide_ring': Stage(
        'after', reads={**_CONTINUED, 'cursor': 'state.pbd_ring_cursor', 'normal': 'state.pbd_ring_normal'},
        writes={**_MOVED, 'cursor': 'state.pbd_ring_cursor'},
        constants=('radius', 'weights', 'chains', 'guides', 'constraint_valid', 'iterations'),
        entry=pbd_guide_ring.entry),
    'pbd_hanging_nodes': Stage(
        'after', reads=_CONTINUED, writes=_MOVED,
        constants=('rest_position', 'weights', 'bindings', 'constraint_valid', 'iterations'),
        entry=pbd_hanging_nodes.run),
    'pbd_hinge_plastic': Stage(
        'after',
        reads={**_CONTINUED, 'active': 'state.pbd_hinge_active', 'angle': 'state.pbd_hinge_angle',
               'plastic_rest_angle': 'state.pbd_hinge_rest_angle'},
        writes={**_MOVED, 'active': 'state.pbd_hinge_active', 'angle': 'state.pbd_hinge_angle',
                'plastic_rest_angle': 'state.pbd_hinge_rest_angle'},
        constants=('rest_angle', 'yield_min', 'yield_max', 'compliance', 'hinges', 'constraint_valid', 'iterations',
                   'substeps', 'hinge_id'),
        entry=pbd_hinge_plastic.entry),
    'pbd_inertia_shape': Stage(
        'after', reads=_CONTINUED, writes=_MOVED,
        constants=('fixed_mass', 'membership', 'frame', 'target', 'compliance', 'iterations'),
        entry=pbd_inertia_shape.run),
    'pbd_isometric_bend': Stage(
        'after', reads=_CONTINUED, writes=_MOVED,
        constants=('rest_position', 'compliance', 'hinges', 'constraint_valid', 'iterations'),
        entry=pbd_isometric_bend.run),
    'pbd_layer_thickness': Stage(
        'after', reads=_CONTINUED, writes=_MOVED,
        constants=('weights', 'thickness', 'compliance', 'bindings', 'constraint_valid', 'iterations'),
        entry=pbd_layer_thickness.run),
    'pbd_local_modes': Stage(
        'after', reads=_CONTINUED, writes=_MOVED,
        constants=('fixed_mass', 'rest_position', 'membership', 'modes', 'limits', 'member_weight', 'compliance'),
        entry=pbd_local_modes.run),
    'pbd_mass_ports': Stage(
        'after',
        reads={**_CONTINUED, 'mass': 'state.pbd_port_mass', 'multiplier': 'state.pbd_port_multiplier',
               'history_valid': 'state.pbd_port_history_valid', 'history_timestep': 'state.pbd_port_timestep',
               'request': 'state.pbd_port_request', 'inflow_velocity': 'state.pbd_port_inflow_velocity'},
        writes={**_MOVED, **_MASSES, 'mass': 'state.pbd_port_mass', 'multiplier': 'state.pbd_port_multiplier',
                'history_valid': 'state.pbd_port_history_valid', 'history_timestep': 'state.pbd_port_timestep'},
        constants=('nodes', 'endpoints', 'rest_length', 'compliance', 'constraint_valid', 'node', 'minimum_mass',
                   'iterations'),
        entry=pbd_mass_ports.entry),
    'pbd_mass_transfer': Stage(
        'after',
        reads={**_CONTINUED, 'mass': 'state.pbd_transfer_mass', 'requested': 'state.pbd_transfer_requested',
               'history_inv_mass': 'state.pbd_transfer_history_inv_mass',
               'history_valid': 'state.pbd_transfer_history_valid',
               'history_multiplier': 'state.pbd_transfer_history_multiplier'},
        writes={**_MOVED, **_MASSES, 'mass': 'state.pbd_transfer_mass',
                'history_inv_mass': 'state.pbd_transfer_history_inv_mass',
                'history_valid': 'state.pbd_transfer_history_valid',
                'history_multiplier': 'state.pbd_transfer_history_multiplier'},
        constants=('fixed', 'transfers', 'request_valid', 'endpoints', 'rest_length', 'compliance',
                   'constraint_valid', 'iterations'),
        entry=pbd_mass_transfer.entry),
    'pbd_material_anchor_path': Stage(
        'after',
        reads={**_CONTINUED, 'time': 'state.pbd_anchor_path_time', 'target': 'state.pbd_anchor_path_target',
               'target_velocity': 'state.pbd_anchor_path_target_velocity'},
        writes=_MOVED,
        constants=('triangles', 'faces', 'key_time', 'key_weights', 'rate', 'compliance', 'constraint_valid',
                   'iterations'),
        entry=pbd_material_anchor_path.entry),
    'pbd_membrane_plasticity': Stage(
        'after',
        reads={**_CONTINUED, 'rest': 'state.pbd_membrane_rest', 'dissipation': 'state.pbd_membrane_dissipation',
               'failed': 'state.pbd_membrane_failed'},
        writes={**_MOVED, 'rest': 'state.pbd_membrane_rest', 'dissipation': 'state.pbd_membrane_dissipation',
                'failed': 'state.pbd_membrane_failed'},
        constants=('material', 'yield_limit', 'flow_rate', 'compliance', 'triangles', 'constraint_valid',
                   'iterations', 'failure_limit'),
        entry=pbd_membrane_plasticity.entry),
    'pbd_mixed_step': Stage('step', option='advance', value='pbd_mixed_step'),
    'pbd_momentum_restore': Stage(
        'after', reads=_NODES, writes=_SPED,
        constants=('target_linear', 'target_angular'),
        entry=pbd_momentum_restore.run),
    'pbd_moving_boundary': Stage(
        'after', reads=_CONTINUED, writes=_MOVED,
        constants=('nodes', 'plane_point', 'normal', 'plane_velocity', 'compliance', 'friction', 'constraint_valid',
                   'iterations'),
        entry=pbd_moving_boundary.run),
    'pbd_multirate': Stage('step', option='advance', value='pbd_multirate'),
    'pbd_open_chamber': Stage(
        'after', reads=_CONTINUED, writes=_MOVED,
        constants=('rest_volume', 'compliance', 'triangles', 'rings', 'constraint_valid', 'iterations'),
        entry=pbd_open_chamber.run),
    'pbd_orientation_anchor': Stage(
        'after', reads=_CONTINUED, writes=_MOVED,
        constants=('nodes', 'weights', 'target_axis', 'compliance', 'constraint_valid', 'iterations'),
        entry=pbd_orientation_anchor.run),
    'pbd_orientation_barrier': Stage(
        'after', reads=_CONTINUED, writes=_MOVED,
        constants=('reference', 'endpoints', 'min_ratio', 'compliance', 'constraint_valid', 'iterations'),
        entry=pbd_orientation_barrier.run),
    'pbd_overlap_clusters': Stage(
        'after', reads=_CONTINUED, writes=_MOVED,
        constants=('fixed_mass', 'rest_position', 'membership', 'member_weight', 'compliance', 'iterations'),
        entry=pbd_overlap_clusters.run),
    'pbd_path_ratio': Stage(
        'after', reads=_CONTINUED, writes=_MOVED,
        constants=('ratio', 'offset', 'compliance', 'path_a', 'path_b', 'constraint_valid', 'iterations'),
        entry=pbd_path_ratio.run),
    'pbd_piston_chamber': Stage(
        'before',
        reads={'position': 'state.pbd_position', 'inv_mass': 'state.pbd_inv_mass', 'valid': 'state.pbd_valid',
               'enabled': 'state.pbd_enabled', 'acceleration': 'state.pbd_acceleration',
               'settled_position': 'state.pbd_piston_position', 'stroke': 'state.pbd_piston_stroke',
               'next_stroke': 'state.pbd_piston_next_stroke', 'internal_energy': 'state.pbd_piston_internal_energy',
               'base_acceleration': 'state.pbd_piston_acceleration', 'device': 'device'},
        writes={'acceleration': 'state.pbd_acceleration', 'settled_position': 'state.pbd_piston_position',
                'stroke': 'state.pbd_piston_stroke', 'internal_energy': 'state.pbd_piston_internal_energy'},
        constants=('triangles', 'face_chamber', 'chamber_piston', 'piston_area', 'external_pressure',
                   'chamber_valid'),
        entry=pbd_piston_chamber.entry),
    'pbd_principal_limits': Stage(
        'after', reads=_CONTINUED, writes=_MOVED,
        constants=('reference', 'lower', 'upper', 'compliance', 'tets', 'constraint_valid', 'iterations'),
        entry=pbd_principal_limits.run),
    'pbd_pulley_chain': Stage(
        'after', reads=_CONTINUED, writes=_MOVED,
        constants=('ratio', 'rest_length', 'compliance', 'paths', 'constraint_valid', 'iterations'),
        entry=pbd_pulley_chain.run),
    'pbd_rail_slider': Stage(
        'after', reads=_CONTINUED, writes=_MOVED,
        constants=('weights', 'compliance', 'material', 'rails', 'constraint_valid', 'iterations'),
        entry=pbd_rail_slider.run),
    'pbd_reel_chain': Stage(
        'after',
        reads={**_CONTINUED, 'available_length': 'state.pbd_reel_available_length',
               'reel_speed': 'state.pbd_reel_speed'},
        writes={**_MOVED, 'available_length': 'state.pbd_reel_available_length'},
        constants=('chains', 'segment_length', 'min_length', 'max_length', 'compliance', 'constraint_valid',
                   'iterations'),
        entry=pbd_reel_chain.entry),
    'pbd_region_centroid': Stage(
        'after', reads=_CONTINUED, writes=_MOVED,
        constants=('membership', 'target', 'compliance', 'fixed_mass', 'iterations'),
        entry=pbd_region_centroid.run),
    'pbd_region_gap': Stage(
        'after', reads=_CONTINUED, writes=_MOVED,
        constants=('weights', 'direction', 'lower', 'upper', 'compliance', 'iterations'),
        entry=pbd_region_gap.run),
    'pbd_region_iterations': Stage('step', option='advance', value='pbd_region_iterations'),
    'pbd_region_twist': Stage(
        'after',
        reads={**_CONTINUED, 'angle': 'state.pbd_twist_angle', 'angle_valid': 'state.pbd_twist_angle_valid'},
        writes={**_MOVED, 'angle': 'state.pbd_twist_angle', 'angle_valid': 'state.pbd_twist_angle_valid'},
        constants=('rest_position', 'membership', 'axis', 'lower', 'upper', 'compliance', 'iterations',
                   'fixed_mass'),
        entry=pbd_region_twist.entry),
    'pbd_region_volume': Stage(
        'after', reads=_CONTINUED, writes=_MOVED,
        constants=('rest_volume', 'compliance', 'endpoints', 'membership', 'constraint_valid', 'iterations'),
        entry=pbd_region_volume.run),
    'pbd_release_energy': Stage(
        'before',
        reads={'sim': 'sim', 'position': 'state.pbd_position', 'velocity': 'state.pbd_velocity',
               'inv_mass': 'state.pbd_inv_mass', 'valid': 'state.pbd_valid', 'enabled': 'state.pbd_enabled',
               'constraint_valid': 'state.pbd_distance_valid', 'constraint_id': 'state.pbd_distance_id',
               'rest_length': 'state.pbd_distance_rest', 'compliance': 'state.pbd_distance_compliance',
               'history_valid': 'state.pbd_history_valid', 'multiplier': 'state.pbd_history_multiplier',
               'history_timestep': 'state.pbd_history_timestep', 'released': 'state.pbd_release_released',
               'release': 'state.pbd_release_request', 'device': 'device'},
        writes={'velocity': 'state.pbd_velocity', 'constraint_valid': 'state.pbd_distance_valid',
                'history_valid': 'state.pbd_history_valid', 'multiplier': 'state.pbd_history_multiplier',
                'released': 'state.pbd_release_released'},
        constants=('return_fraction',),
        entry=pbd_release_energy.entry),
    'pbd_restart': Stage('tool', reads={'sim': 'sim'}, entry=pbd_restart.run),
    'pbd_scene_layout': Stage('tool', entry=pbd_scene_layout.run),
    'pbd_shape_matching': Stage(
        'after', reads=_CONTINUED, writes=_MOVED,
        constants=('fixed_mass', 'rest_position', 'membership', 'iterations'),
        entry=pbd_shape_matching.run),
    'pbd_shard_layout': Stage('tool', reads={'sim': 'sim'}, entry=pbd_shard_layout.run),
    'pbd_shear': Stage(
        'after', reads=_CONTINUED, writes=_MOVED,
        constants=('material', 'compliance', 'triangles', 'constraint_valid', 'iterations'),
        entry=pbd_shear.run),
    'pbd_slack_pool': Stage(
        'after', reads=_CONTINUED, writes=_MOVED,
        constants=('rest_length', 'lower', 'upper', 'weight', 'budget', 'compliance', 'paths', 'branch_valid',
                   'iterations'),
        entry=pbd_slack_pool.run),
    'pbd_strain_limit': Stage(
        'after', reads=_CONTINUED, writes=_MOVED,
        constants=('rest_length', 'compression', 'stretch', 'endpoints', 'constraint_valid', 'iterations'),
        entry=pbd_strain_limit.run),
    'pbd_surface_bind': Stage(
        'after', reads=_CONTINUED, writes=_MOVED,
        constants=('weights', 'compliance', 'bindings', 'constraint_valid', 'iterations'),
        entry=pbd_surface_bind.run),
    'pbd_surface_fiber': Stage(
        'after', reads=_CONTINUED, writes=_MOVED,
        constants=('material', 'direction', 'compliance', 'triangles', 'constraint_valid', 'iterations'),
        entry=pbd_surface_fiber.run),
    'pbd_surface_growth': Stage(
        'after',
        reads={**_CONTINUED, 'material': 'state.pbd_growth_material',
               'effective_time': 'state.pbd_growth_effective_time'},
        writes={**_MOVED, 'material': 'state.pbd_growth_material'},
        constants=('direction', 'region', 'growth_rate', 'lower', 'upper', 'triangles', 'constraint_valid',
                   'iterations'),
        entry=pbd_surface_growth.entry),
    'pbd_surface_slider': Stage(
        'after', reads={**_CONTINUED, 'face': 'state.pbd_slider_face', 'weights': 'state.pbd_slider_weights'},
        writes={**_MOVED, 'face': 'state.pbd_slider_face', 'weights': 'state.pbd_slider_weights'},
        constants=('points', 'triangles', 'adjacency', 'compliance', 'constraint_valid', 'iterations'),
        entry=pbd_surface_slider.entry),
    'pbd_surface_volume': Stage(
        'after', reads=_CONTINUED, writes=_MOVED,
        constants=('rest_volume', 'compliance', 'triangles', 'face_component', 'constraint_valid', 'iterations'),
        entry=pbd_surface_volume.run),
    'pbd_tet_fiber_strain': Stage(
        'after', reads=_CONTINUED, writes=_MOVED,
        constants=('reference', 'tets', 'directions', 'compression', 'extension', 'compliance', 'constraint_valid',
                   'iterations'),
        entry=pbd_tet_fiber_strain.run),
    'pbd_tet_shear': Stage(
        'after', reads=_CONTINUED, writes=_MOVED,
        constants=('reference', 'compliance', 'tets', 'axis_pairs', 'constraint_valid', 'iterations'),
        entry=pbd_tet_shear.run),
    'pbd_thermal_strain': Stage(
        'after',
        reads={**_CONTINUED, 'temperature': 'state.pbd_thermal_temperature',
               'rest_length': 'state.pbd_plastic_rest_length'},
        writes=_MOVED,
        constants=('original_length', 'reference_temperature', 'expansion', 'compliance', 'endpoints',
                   'constraint_valid', 'iterations'),
        entry=pbd_thermal_strain.entry),
    'pbd_transverse_contraction': Stage(
        'after', reads=_CONTINUED, writes=_MOVED,
        constants=('reference', 'contraction', 'compliance', 'tets', 'constraint_valid', 'iterations'),
        entry=pbd_transverse_contraction.run),
    'pbd_travelling_mass': Stage(
        'after',
        reads={**_CONTINUED, 'mass': 'state.pbd_travel_mass', 'arc_length': 'state.pbd_travel_arc_length',
               'load_mass': 'state.pbd_travel_load_mass', 'load_valid': 'state.pbd_travel_load_valid',
               'history_nodes': 'state.pbd_travel_history_nodes', 'history_shares': 'state.pbd_travel_history_shares'},
        writes={**_MOVED, **_MASSES, 'mass': 'state.pbd_travel_mass',
                'history_nodes': 'state.pbd_travel_history_nodes',
                'history_shares': 'state.pbd_travel_history_shares'},
        constants=('path', 'endpoints', 'rest_length', 'constraint_valid', 'iterations'),
        entry=pbd_travelling_mass.entry),
    'pbd_triangle_conformal': Stage(
        'after', reads=_CONTINUED, writes=_MOVED,
        constants=('reference', 'compliance', 'triangles', 'constraint_valid', 'iterations'),
        entry=pbd_triangle_conformal.run),
    'pbd_vector_angle_limits': Stage(
        'after', reads=_CONTINUED, writes=_MOVED,
        constants=('lower', 'upper', 'compliance', 'endpoints', 'constraint_valid', 'iterations'),
        entry=pbd_vector_angle_limits.run),
    'pbd_velocity_tangent': Stage(
        'after', reads=_NODES, writes=_SPED,
        constants=('endpoints', 'constraint_valid', 'length_rate', 'side', 'iterations'),
        entry=pbd_velocity_tangent.run),
    'pbd_volume': Stage('step', option='advance', value='pbd_mixed_step'),
    'pbd_volume_ratio': Stage(
        'after', reads=_CONTINUED, writes=_MOVED,
        constants=('target_ratio', 'compliance', 'endpoints', 'membership', 'constraint_valid', 'iterations'),
        entry=pbd_volume_ratio.run),
    'pbd_volume_relaxation': Stage(
        'after', reads={**_CONTINUED, 'material_volume': 'state.pbd_relaxation_material_volume'},
        writes={**_MOVED, 'material_volume': 'state.pbd_relaxation_material_volume'},
        constants=('endpoints', 'rest_volume', 'relaxation_time', 'recovery_time', 'min_ratio', 'max_ratio',
                   'compliance', 'constraint_valid', 'iterations', 'substeps'),
        entry=pbd_volume_relaxation.entry),
    'pbd_volume_smoothing': Stage(
        'after', reads=_CONTINUED, writes=_MOVED,
        constants=('rest_volume', 'compliance', 'triangles', 'face_component', 'face_valid', 'iterations'),
        entry=pbd_volume_smoothing.run),
    'pbd_volume_step': Stage(
        'after', reads=_CONTINUED, writes=_MOVED,
        constants=('endpoints', 'rest_volume', 'strength', 'constraint_valid', 'iterations'),
        entry=pbd_volume_step.run),
    'pbd_weave_lock': Stage(
        'after', reads=_CONTINUED, writes=_MOVED,
        constants=('material', 'directions', 'lower', 'upper', 'compliance', 'triangles', 'constraint_valid',
                   'iterations'),
        entry=pbd_weave_lock.run),
    'pbd_woven_response': Stage(
        'after', reads=_CONTINUED, writes=_MOVED,
        constants=('material', 'direction', 'tension_compliance', 'compression_compliance', 'cross_compliance',
                   'triangles', 'constraint_valid', 'iterations'),
        entry=pbd_woven_response.run),
    'pbd_zip_front': Stage(
        'after',
        reads={**_CONTINUED, 'front': 'state.pbd_zip_front', 'history_endpoints': 'state.pbd_zip_endpoints',
               'history_weights': 'state.pbd_zip_weights', 'history_closure': 'state.pbd_zip_closure',
               'history_multiplier': 'state.pbd_zip_multiplier'},
        writes={**_MOVED, 'history_endpoints': 'state.pbd_zip_endpoints', 'history_weights': 'state.pbd_zip_weights',
                'history_closure': 'state.pbd_zip_closure', 'history_multiplier': 'state.pbd_zip_multiplier'},
        constants=('reference_position', 'curve_a', 'curve_b', 'bounds', 'compliance', 'constraint_valid',
                   'iterations', 'reverse'),
        entry=pbd_zip_front.entry),
}

_MASKS = tuple(name + '_valid' for name in ports.FAMILIES)


def _term(item):
    return item.name if isinstance(item, ops.Use) else item


def _keeps_state(name):
    """Whether term ``name`` writes a field it carries from step to step (one copy per simulation)."""
    stage = OPERATORS.get(name)
    if stage is None or stage.mode not in ('before', 'after'):
        return False
    carried = {f'state.pbd_{field}' for field in _CARRIED.get(name, ())}
    return any(target in carried for target in stage.writes.values())


def _refuse_repeated(terms):
    """Refuse a term listed more than once in ``terms`` when it writes a field it carries.

    Such a field holds one copy: a second copy of the term would read what the first one just wrote
    and apply its history again (creep twice, a drive account debited twice). A term that carries no
    state, or only reads its carried inputs, may be listed more than once.
    """
    names = [_term(item) for item in terms]
    repeated = sorted({name for name in names if names.count(name) > 1 and _keeps_state(name)})
    if repeated:
        raise OptionsError(f'pbd Options.terms: {", ".join(repeated)} {"is" if len(repeated) == 1 else "are"} listed '
                           'more '
                           'than once in terms; its carried fields hold one copy, so give one ops.Use per term')


def _carried(options, real):
    """Initial arrays of ``options.carried`` in their stored dtypes, checked against the switched-on terms."""
    given = dict(options.carried or {})
    known = {name for table in (_CARRIED, _PRODUCED) for names in table.values() for name in names}
    unknown = sorted(set(given) - known)
    if unknown:
        raise OptionsError(f'pbd Options.carried: unknown carried field {", ".join(unknown)}')
    selected = [_term(item) for item in options.terms] + ([options.advance] if options.advance else [])
    missing = sorted({f'{name} ({term})' for term in selected for name in _CARRIED.get(term, ()) if name not in given})
    if missing:
        raise OptionsError(f'pbd Options.carried: carried fields missing: {", ".join(missing)}')
    arrays = {}
    for name, value in given.items():
        value = np.asarray(value)
        if value.ndim < 1:
            raise OptionsError(f'pbd Options.carried: carried field {name} needs the environment axis first')
        if value.dtype == np.bool_:
            arrays[name] = value.copy()
        elif value.dtype.kind in 'iu':
            if value.size and (value.min() < np.iinfo(np.int32).min or value.max() > np.iinfo(np.int32).max):
                raise OptionsError(f'pbd Options.carried: carried field {name} is outside the int32 range')
            arrays[name] = value.astype(np.int32)
        elif value.dtype.kind == 'f':
            arrays[name] = value.astype(real)
        else:
            raise InvalidTypeError(f'pbd Options.carried: carried field {name} must be bool, integer or real')
    return arrays


@dataclass(frozen=True)
class Options:
    """PBD advance over one plan.

    plan          the static topology, schedule and mode (``ns.pbd.Plan``).
    position      node positions, ``(nenv, nnode, 3)``.
    velocity      node velocities, ``(nenv, nnode, 3)``.
    acceleration  node accelerations, ``(nenv, nnode, 3)``.
    inv_mass      node inverse masses, ``(nenv, nnode)``; zero fixes a node.
    valid         node masks, ``(nenv, nnode)`` bool.
    families      ``(ids, rest, compliance, valid)`` per constraint family of the plan, by family name.
    enabled       per-environment bool mask of the environments the step advances.
    old_outputs   scratch fields seeded by unprefixed name, in ``read`` shapes and dtypes.
    terms         operators that run on every step (before or after it) or after a reset: names, or
                  ``ns.ops.Use(name, constant=value, ...)`` for the constants their row names.
    carried       initial arrays, environment axis first, of the state that switched-on terms carry from
                  step to step and of their per-step inputs, by name (table below). Each is declared as
                  ``pbd_<name>`` and kept until the term or ``Solver.write`` changes it; a reset restores
                  the initial array.
    advance       an operator that replaces the projection of the plan's mode (table at the end).
    advance_inputs  its constants, by name.

    Terms (``after``, one more constraint of the step just taken) and the carried fields they need;
    ``*`` marks an input the term only reads:

    pbd_axial_creep        creep_rest_length, creep_accumulated (nenv, C); creep_stress* (nenv, C)
    pbd_axial_relaxation   relaxation_history (nenv, C, B)
    pbd_bilayer_curvature  bilayer_rest_angle* (nenv, H); bilayer_temperature* (nenv, H, 2)
    pbd_crease_strip       crease_angle (nenv, H); crease_angle_valid (nenv,) bool
    pbd_distance_plastic   plastic_rest_length (nenv, C)
    pbd_hinge_plastic      hinge_active (nenv, H) bool; hinge_angle, hinge_rest_angle (nenv, H)
    pbd_region_twist       twist_angle (nenv,); twist_angle_valid (nenv,) bool
    pbd_thermal_strain     plastic_rest_length* (nenv, C), shared with pbd_distance_plastic;
                           thermal_temperature* (nenv, nnode)
    pbd_anchor_budget      anchor_balance (nenv, D); anchor_previous (nenv, C, 3), set to anchor_current
                           after each step; anchor_current* (nenv, C, 3)
    pbd_goal_motion        goal_previous_pose (nenv, G, 7), set to goal_current_pose after each step;
                           goal_current_pose* (nenv, G, 7)
    pbd_material_anchor_path  anchor_path_time* (nenv, C); anchor_path_target*,
                           anchor_path_target_velocity* (nenv, C, 3)
    pbd_guide_ring         ring_cursor (nenv, C) int; ring_normal* (nenv, C, 3)
    pbd_reel_chain         reel_available_length (nenv, C); reel_speed* (nenv, C)
    pbd_surface_slider     slider_face (nenv, C) int, -1 switches a slider off; slider_weights (nenv, C, 3)
    pbd_surface_growth     growth_material (nenv, F, 3, 2); growth_effective_time* (nenv, R)
    pbd_membrane_plasticity  membrane_rest (nenv, F, 3); membrane_dissipation (nenv, F);
                           membrane_failed (nenv, F) bool; ``failure_limit=None`` keeps faces whole
    pbd_chamber_valves     chamber_inventory (nenv, C); valve_opening* (nenv, M)
    pbd_gas_cavity         gas_internal_energy (nenv, C)
    pbd_volume_relaxation  relaxation_material_volume (nenv, C); the initial array is the history a
                           reset restores (normally the rest volumes)
    pbd_zip_front          zip_endpoints (nenv, C, 2, 2) int, zip_weights (nenv, C, 2, 2), zip_closure
                           (nenv, C), zip_multiplier (nenv, C, 3), zeros for no history; zip_front* (nenv,)

    ``sim.configure`` refuses the constants that name the items a history belongs to
    (``Solver.TERM_IDENTITY``), because the history stays in its slots. Attach again, or clear or
    replace the history with ``sim.solver('pbd').write``:

    pbd_axial_creep        material_id, original_length, endpoints; creep_rest_length, creep_accumulated
    pbd_axial_relaxation   endpoints; relaxation_history
    pbd_chain_collapse     chains; collapse_rest_length, collapse_compliance, collapse_multiplier
    pbd_mass_ports         nodes, endpoints; port_mass, port_multiplier, port_history_valid
    pbd_mass_transfer      endpoints, rest_length, compliance; transfer_history_valid,
                           transfer_history_multiplier
    pbd_distance_plastic   endpoints; plastic_rest_length
    pbd_thermal_strain     endpoints; plastic_rest_length
    pbd_volume_relaxation  endpoints; relaxation_material_volume
    pbd_hinge_plastic      hinge_id, hinges; hinge_active
    pbd_crease_strip       hinges; crease_angle_valid
    pbd_membrane_plasticity  triangles; membrane_rest, membrane_dissipation, membrane_failed
    pbd_surface_growth     triangles; growth_material
    pbd_surface_slider     triangles, points; slider_face, slider_weights
    pbd_guide_ring         chains; ring_cursor
    pbd_reel_chain         chains; reel_available_length
    pbd_region_twist       membership, axis, rest_position; twist_angle_valid

    A term that writes its carried fields may be listed only once in ``terms``.

    Terms that change nodes or links (``after``); they rewrite ``inv_mass``, ``fixed``, ``dynamic``
    and, where nodes come or go, ``valid`` of the step state. Their nodes should carry no plan
    family rows, or rows whose mask is off:

    pbd_chain_collapse     collapse_rest_length, collapse_compliance, collapse_multiplier (nenv, K, N), the
                           link from each slot of ``chains`` (K, N) to the next live slot; collapse_requests
                           (nenv, K, R) int, PBD node indices to remove, -1 for none, cleared by each step.
                           A removed node becomes invalid
    pbd_edge_refine        the runtime edges and history of pbd_dynamic_topology (edge_endpoints, edge_id,
                           edge_rest, edge_compliance, edge_valid, edge_history_id, edge_history_endpoints,
                           edge_history_multiplier), here also written; refine_parent (nenv, R) int,
                           refine_ratio (nenv, R), refine_share (nenv, R, 2), refine_child_id (nenv, R, 2)
                           int, refine_enabled (nenv, R) bool, cleared by each step. Invalid PBD nodes are
                           the free slots a split brings in
    pbd_edge_flip          flip_triangles (nenv, F, 3) int; flip_requests (nenv, R, 2) int, cleared by each
                           step; flip_history_id (nenv, 3F) int, flip_history_endpoints (nenv, 3F, 2) int,
                           flip_history_multiplier (nenv, 3F), ids -1 for none
    pbd_mass_ports         port_mass (nenv, N), the stock of each system node ``nodes`` (N,), locks
                           included; port_multiplier (nenv, D); port_history_valid (nenv, D) bool;
                           port_timestep (nenv,); port_request* (nenv, P); port_inflow_velocity*
                           (nenv, P, 3)
    pbd_mass_transfer      transfer_mass (nenv, nnode); transfer_requested* (nenv, R);
                           transfer_history_inv_mass (nenv, nnode), transfer_history_valid (nenv, C) bool,
                           transfer_history_multiplier (nenv, C), false and zero for no history
    pbd_travelling_mass    travel_mass (nenv, nnode), node masses with the load shares they hold;
                           travel_arc_length*, travel_load_mass* (nenv, L), travel_load_valid* (nenv, L)
                           bool; travel_history_nodes (nenv, L, 2) int, travel_history_shares (nenv, L, 2),
                           zero shares for no history

    Terms that run before the step:

    pbd_piston_chamber     piston_position (nenv, nnode, 3) and piston_stroke (nenv, S), the node
                           positions and stroke the gas was last settled at (initially the start
                           positions and stroke); piston_internal_energy (nenv, C); piston_next_stroke*
                           (nenv, S), the current stroke; piston_acceleration* (nenv, nnode, 3), the base
                           acceleration: before each step the gas is settled to the current positions
                           and stroke and the step's acceleration input becomes the base plus inverse
                           mass times the pressure node force
    pbd_release_energy     release_released (nenv, D) bool, links already released;
                           release_request* (nenv, D) bool, links to release before the next step;
                           needs ``Plan(mode='frame')`` and positive compliance on released links. The
                           released links leave the ``distance_valid`` mask and the frame history

    Terms without carried fields (``after``); ``ops.Use(name, ...)`` gives exactly the constants
    their ``OPERATORS`` row names, fixed for the run, and optional parameters keep their defaults:

    moving nodes           pbd_arc_transmission, pbd_chain_curvature, pbd_curve_length, pbd_curve_stitch,
                           pbd_path_ratio, pbd_pulley_chain, pbd_rail_slider, pbd_slack_pool,
                           pbd_strain_limit, pbd_vector_angle_limits, pbd_orientation_barrier,
                           pbd_dihedral, pbd_isometric_bend, pbd_face_orientation, pbd_shear,
                           pbd_surface_fiber, pbd_weave_lock, pbd_woven_response, pbd_triangle_conformal,
                           pbd_layer_thickness, pbd_surface_bind, pbd_hanging_nodes, pbd_tet_shear,
                           pbd_tet_fiber_strain, pbd_transverse_contraction, pbd_principal_limits,
                           pbd_region_volume, pbd_surface_volume, pbd_open_chamber,
                           pbd_connected_chambers, pbd_volume_ratio, pbd_volume_smoothing,
                           pbd_volume_step, pbd_shape_matching, pbd_cluster_distance,
                           pbd_cluster_gyration, pbd_cluster_joint, pbd_cluster_targets,
                           pbd_inertia_shape, pbd_local_modes, pbd_overlap_clusters,
                           pbd_region_centroid, pbd_region_gap, pbd_orientation_anchor,
                           pbd_frame_alignment, pbd_moving_boundary
    velocities only        pbd_cluster_damping, pbd_directional_damping, pbd_momentum_restore,
                           pbd_velocity_tangent: they change the recovered velocities, never positions

    The cluster terms and pbd_region_centroid take ``fixed_mass`` (scalar, ``(nnode,)`` or
    ``(nenv, nnode)``), the mass of nodes the step holds fixed, which still weigh in their fits.
    These terms store only positions and velocities; their multipliers and diagnostics are dropped.

    The anchor, pose, path, ring and reel terms, and every term without carried fields, act after
    the last substep of a ``Plan(mode='compliant', substeps>1)`` and recover velocity over the whole
    step; ``pbd_goal_motion(substeps=S)`` subdivides the continued step into ``S`` of its own.

    Advances (``advance``): plan; ``advance_inputs``; carried fields, ``*`` an input the advance only
    reads, ``+`` an output written only when given. In mode ``distance`` an advance projects rigidly,
    in mode ``compliant`` with the compliance it is given.

    pbd_colored_step       Plan(mode='mixed') with distance and area rows of zero compliance; colors
                           (D + F,) int, iterations; color_solved+ (nenv, D + F) bool. The plan's
                           schedule is not used and the residuals stay zero
    pbd_color_balance      as pbd_colored_step; also workload (D + F,) or (nenv, D + F) int and
                           batch_count; color_solved+, color_executions+ (nenv, D + F) int
    pbd_mixed_step         Plan(mode='mixed') with distance and angle rows of zero compliance;
                           iterations, volume_endpoints (V, 4) int, rest_volume, strength (nenv, V),
                           volume_valid (nenv, V) bool. Multipliers and residuals stay zero
    pbd_multirate          Plan(mode='mixed') with distance rows; iterations, period and phase (one per
                           group: distance, then volume) and optionally the volume group
                           volume_endpoints (V, 4) int, volume_rest, volume_compliance, volume_id (int),
                           volume_valid (bool) (nenv, V); rate_tick (nenv, G) int, rate_elapsed
                           (nenv, G), rate_id (nenv, D + V) int, rate_rest, rate_scale, rate_multiplier
                           (nenv, D + V): zeros with rate_id -1 start without history
    pbd_compliance_switch  Plan(mode='frame'); switch_compliance* (nenv, D), the material of the step;
                           switch_policy* (nenv, D) int: 0 keeps the force, 1 solves cold, 2 skips
    pbd_region_iterations  Plan(mode='distance' or 'compliant'), its iterations the scan cap;
                           region_id (nenv, D) int, region_weight (nenv, R), min_rounds (nenv, R) int,
                           optionally tolerance; region_budget* (nenv,) int; region_schedule+
                           (nenv, iterations) int, region_rounds+ (nenv, R) int
    pbd_dynamic_topology   Plan(mode='distance' or 'compliant') without distance rows; edge_endpoints*
                           (nenv, C, 2) int, edge_id* (nenv, C) int, edge_rest*, edge_compliance*
                           (nenv, C), edge_valid* (nenv, C) bool, the edges of the next step;
                           edge_history_id (nenv, C) int, edge_history_endpoints (nenv, C, 2) int,
                           edge_history_multiplier (nenv, C), ids -1 for none; edge_count+ (nenv,) int,
                           edge_offsets+ (nenv, nnode + 1) int, edge_incident+ (nenv, 2C) int
    pbd_dynamic_coloring   as pbd_dynamic_topology; also color_budget; edge_count+, edge_colors+
                           (nenv, C) int

    Tools (``sim.tool(name, ...)``, not ``terms``): pbd_restart (no keywords: the checkpoint bytes of
    the last committed step; ``snapshot=``, optionally ``reset=`` (nenv,) bool: binds the next step from
    it), pbd_scene_layout (``position``, ``inv_mass`` and its other keywords: the constraint tables of a
    mesh), pbd_shard_layout (``groups``, ``G=1``; host batch only, no carried fields).

    ``pbd_angle_step`` and ``pbd_area_step``, marked standalone, are not part of the step: the
    advance uses only their gradient and prediction helpers.
    """

    plan: Plan
    position: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray
    inv_mass: np.ndarray
    valid: np.ndarray
    families: Mapping
    enabled: np.ndarray | None = None
    old_outputs: Mapping | None = None
    terms: tuple = ()
    carried: Mapping | None = None
    advance: str | None = None
    advance_inputs: Mapping | None = None

    topic = 'pbd'

    def _variant(self):
        """Check ``advance`` against the plan and its inputs; returns its row of ``_VARIANTS`` or None."""
        if self.advance is None:
            if self.advance_inputs:
                raise OptionsError('pbd Options.advance_inputs: advance_inputs without advance')
            return None
        if self.advance not in _VARIANTS:
            raise OptionsError(f'pbd Options.advance: advance {self.advance!r}; expected one of {", ".join(_VARIANTS)}')
        step, modes, required, optional = _VARIANTS[self.advance]
        if self.plan.mode not in modes:
            raise OptionsError(f'pbd Options.advance: advance {self.advance!r} replaces the projection of '
                               f'Plan(mode={" or ".join(map(repr, modes))}), not {self.plan.mode!r}')
        if self.plan.substeps != 1:
            raise OptionsError(f'pbd Options.advance: advance {self.advance!r} takes one substep')
        present = [name for name in _ABSENT.get(self.advance, ()) if getattr(self.plan, name)]
        if present:
            raise OptionsError(f'pbd Options.advance: advance {self.advance!r} has no {", ".join(present)} rows; '
                               'the plan has some')
        soft = [name for name in _HARD.get(self.advance, ())
                if name in self.families and np.any(np.asarray(self.families[name][2]) != 0)]
        if soft:
            raise OptionsError(f'pbd Options.advance: advance {self.advance!r} projects rigidly; '
                               f'nonzero compliance in {", ".join(soft)}')
        given = set(self.advance_inputs or {})
        missing, unknown = sorted(set(required) - given), sorted(given - set(required) - set(optional))
        if missing or unknown:
            raise OptionsError(f'pbd Options.advance: advance {self.advance!r} inputs: missing {missing}, unknown '
                               f'{unknown}')
        if self.advance == 'pbd_multirate' and given & set(optional) and not set(optional) <= given:
            raise OptionsError('pbd Options.advance_inputs: the volume group of pbd_multirate needs '
                               f'{", ".join(optional)}')
        return step

    def attach(self, sim):
        """Build the PBD part of ``sim``; ``Sim.attach`` calls this.

        Parameters
        ----------
        sim : Sim
            The simulation being attached.

        Returns
        -------
        Attachment
            The PBD :class:`Solver` handle, the PBD advance of the plan's mode (with ``advance`` and the
            carried fields of the terms) and its initial arrays.

        Raises
        ------
        ValueError
            The inputs do not fit the plan, ``pbd_release_energy`` is selected without
            ``Plan(mode='frame')``, ``advance`` or its inputs do not fit the plan, a carried field
            names a step field, or a term that writes its carried fields is listed more than once.
        NotImplementedError
            ``advance`` on device ``"trainium"``.
        """
        solver = Solver(sim, self)
        inputs = dict(position=self.position, velocity=self.velocity, acceleration=self.acceleration,
                      inv_mass=self.inv_mass, valid=self.valid, families=self.families)
        inputs.update(enabled=self.enabled, timestep=None, old_outputs=self.old_outputs)
        _refuse_repeated(self.terms)
        carried = _carried(self, sim._data.dtype)
        if self.plan.mode != 'frame' and any(_term(item) == 'pbd_release_energy' for item in self.terms):
            raise OptionsError("pbd Options.terms: pbd_release_energy needs Plan(mode='frame')")
        variant = self._variant()
        if variant is not None:
            nnode = np.shape(self.position)[1] if np.ndim(self.position) >= 2 else 0
            _check_advance_inputs(self.advance, self.advance_inputs or {}, self.plan, sim._data.nenv, nnode,
                                  np.dtype(sim._data.dtype))
        if sim._device == 'trn' and variant is not None:
            raise NotImplementedError('pbd Options.advance: the resident PBD program runs only the plan\'s own '
                                      'projection; '
                                      f'advance {self.advance!r} is not available on trainium')
        if sim._device == 'trn':
            extensions, initial = step_pbd.resident_config(sim._model, self.plan, **inputs)
            if carried:
                kinds = {'b': 'bool', 'i': 'int', 'f': 'real'}
                extra = tuple(FieldSpec(step_pbd._key(name), value.shape[1:], kinds[value.dtype.kind], 'pbd',
                                        step_pbd._key(name)) for name, value in carried.items())
                extensions = (*extensions, step_extension.carried('pbd_carried', extra))
                initial = {**initial, **{step_pbd._key(name): value for name, value in carried.items()}}
            return Attachment(solver, extensions=extensions, initial=initial)
        item, initial = step_pbd._declaration(sim._model, sim._data.nenv, sim._data.dtype, self.plan, **inputs)
        kinds = {'b': 'bool', 'i': 'int', 'f': 'real'}
        extra = tuple(FieldSpec(step_pbd._key(name), value.shape[1:], kinds[value.dtype.kind], 'pbd',
                                step_pbd._key(name)) for name, value in carried.items())
        clash = sorted({spec.name for spec in extra} & {spec.name for spec in item.state})
        if clash:
            raise OptionsError(f'pbd Options.carried: carried field names a step field: {", ".join(clash)}')
        item = replace(item, state=item.state + extra)
        if variant is not None:
            fields = tuple(name for name in (*_CARRIED.get(self.advance, ()), *_PRODUCED.get(self.advance, ()))
                           if name in carried)
            # The launcher hands a segment only its declared ports, so the advance reads and writes the fields its
            # operator carries or produces through its own binding, with the step code under that binding.
            keys = tuple(map(step_pbd._key, fields))
            binding = replace(item.binding, reads=(*item.binding.reads, *keys), writes=(*item.binding.writes, *keys))
            item = replace(item, binding=binding, variant=self.advance, variant_step=variant,
                           variant_inputs=MappingProxyType(dict(self.advance_inputs or {})), variant_fields=fields,
                           implementation=Implementation(binding, step_pbd.run, step_pbd.build))
        initial.update({step_pbd._key(name): value for name, value in carried.items()})
        role = 'reference' if sim._device == 'reference' else 'kernel'
        this = ops.own_module(step_pbd.__name__)
        if ops.provide(step_pbd.BINDING.segment, role, this) is not this:
            raise ImportError(f'conflicting PBD adapter: {ops.label(step_pbd.BINDING.segment, role)}')
        return Attachment(solver, extensions=(item,), initial=initial)


def _check_advance_inputs(advance, inputs, plan, nenv, nparticle, dtype):
    """Refuse a value of ``Options.advance_inputs`` that the selected advance cannot run, naming the advance, the
    input and the value, before the first step: integer counts, one color per row, per-group clocks, in-range
    volume cells and per-environment tables of the right shape that are finite in the Sim dtype ``dtype``."""

    def fail(name, expected, value):
        raise OptionsError(f'pbd Options.advance: advance {advance!r} input {name} must be {expected}, got {value!r}')

    def count(name, minimum):
        value = inputs[name]
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
            fail(name, f'an integer of at least {minimum}', value)

    def convert(name):
        try:
            return np.asarray(inputs[name])
        except (TypeError, ValueError, OverflowError):
            return np.asarray(None)

    def table(name, kinds, shapes, what):
        array = convert(name)
        if array.dtype.kind not in kinds or array.shape not in shapes:
            fail(name, f'{what} of shape {" or ".join(map(str, shapes))}', inputs[name])
        return array

    def real(name, shape, mask=None, nonnegative=False, why=''):
        array = table(name, 'iuf', (shape,), 'real numbers')
        with np.errstate(over='ignore', invalid='ignore'):
            live = array.astype(dtype)
        if mask is not None:
            live = live[mask]
        where = ' on its valid rows' if mask is not None else ''
        if not np.isfinite(live).all():
            fail(name, f'finite in {dtype.name}{where}{why}', inputs[name])
        if nonnegative and (live < 0).any():
            fail(name, f'nonnegative{where}', inputs[name])

    def cells(name, widths):
        size = len(convert(name)) if convert(name).ndim else 0
        array = table(name, 'iu', tuple((size, width) for width in widths), 'integer node slots')
        if array.size and ((array < 0).any() or (array >= nparticle).any()):
            fail(name, f'node slots in [0, {nparticle})', inputs[name])
        return len(array)

    rows = len(plan.distance) + len(plan.area)
    if 'iterations' in inputs:
        count('iterations', 0)
    if advance in ('pbd_colored_step', 'pbd_color_balance'):
        colors = table('colors', 'iu', ((rows,),), 'integer colors, one per distance row then area row,')
        if (colors < 0).any():
            fail('colors', 'nonnegative', inputs['colors'])
    if advance == 'pbd_color_balance':
        work = table('workload', 'iu', ((rows,), (nenv, rows)), 'integer work, one per row or per environment and '
                     'row,')
        if (work < 0).any():
            fail('workload', 'nonnegative', inputs['workload'])
        count('batch_count', 1)
    if advance == 'pbd_dynamic_coloring':
        count('color_budget', 0)
    if advance == 'pbd_mixed_step':
        volumes = cells('volume_endpoints', (4,))
        valid = table('volume_valid', 'biu', ((nenv, volumes),), 'a validity mask').astype(bool)
        for name in ('rest_volume', 'strength'):
            real(name, (nenv, volumes), valid, why=' (active volume cells require finite rest_volume and strength)')
    if advance == 'pbd_multirate':
        groups = 2 if 'volume_endpoints' in inputs else 1
        clocks = {}
        for name in ('period', 'phase'):
            value = inputs[name]
            if (isinstance(value, (str, bytes)) or not hasattr(value, '__len__') or len(value) != groups
                    or any(isinstance(item, (bool, np.bool_)) or not isinstance(item, (int, np.integer))
                           for item in value)):
                fail(name, f'{groups} integer(s), one per group (distance' + (', then volume)' if groups == 2
                                                                            else ')'), value)
            clocks[name] = tuple(int(item) for item in value)
        if any(not 0 <= phase < period for period, phase in zip(clocks['period'], clocks['phase'], strict=True)):
            fail('phase', f'in [0, period) for each group, with period={inputs["period"]!r}', inputs['phase'])
        if groups == 2:
            volumes = cells('volume_endpoints', (2, 4))
            valid = table('volume_valid', 'biu', ((nenv, volumes),), 'a validity mask').astype(bool)
            table('volume_id', 'iu', ((nenv, volumes),), 'integer constraint ids')
            real('volume_rest', (nenv, volumes), valid)
            real('volume_compliance', (nenv, volumes), valid, nonnegative=True)
    if advance == 'pbd_region_iterations':
        table('region_id', 'iu', ((nenv, len(plan.distance)),), 'integer region ids, one per environment and '
              'distance row,')
        weight = convert('region_weight')
        if weight.ndim != 2:
            fail('region_weight', f'real numbers of shape ({nenv}, regions)', inputs['region_weight'])
        regions = weight.shape[1]
        real('region_weight', (nenv, regions), nonnegative=True)
        if (table('min_rounds', 'iu', ((nenv, regions),), 'integer rounds') < 0).any():
            fail('min_rounds', 'nonnegative', inputs['min_rounds'])
        if 'tolerance' in inputs:
            value = inputs['tolerance']
            if isinstance(value, (bool, np.bool_)) or np.ndim(value):
                fail('tolerance', 'a finite nonnegative number', value)
            real('tolerance', (), nonnegative=True)


def _naming(fields, *constants):
    return MappingProxyType(dict.fromkeys(constants, fields))


# {term: {constant: term fields}} of term constants that name the items (edges, faces, tetrahedra, hinges,
# chains, sliders, regions) whose history the term carries slot by slot. That history stays in its slots, so a
# changed constant would hand one item's history to another item. ``Sim.configure`` refuses them and names the
# fields to write to clear or replace the history instead.
TERM_IDENTITY = MappingProxyType({
    'pbd_axial_creep': _naming('creep_rest_length, creep_accumulated', 'material_id', 'original_length',
                               'endpoints'),
    'pbd_axial_relaxation': _naming('relaxation_history', 'endpoints'),
    'pbd_chain_collapse': _naming('collapse_rest_length, collapse_compliance, collapse_multiplier', 'chains'),
    'pbd_mass_ports': _naming('port_mass, port_multiplier, port_history_valid', 'nodes', 'endpoints'),
    'pbd_mass_transfer': _naming('transfer_history_valid, transfer_history_multiplier', 'endpoints', 'rest_length',
                                 'compliance'),
    'pbd_crease_strip': _naming('crease_angle_valid', 'hinges'),
    'pbd_distance_plastic': _naming('plastic_rest_length', 'endpoints'),
    'pbd_guide_ring': _naming('ring_cursor', 'chains'),
    'pbd_hinge_plastic': _naming('hinge_active', 'hinge_id', 'hinges'),
    'pbd_membrane_plasticity': _naming('membrane_rest, membrane_dissipation, membrane_failed', 'triangles'),
    'pbd_reel_chain': _naming('reel_available_length', 'chains'),
    'pbd_region_twist': _naming('twist_angle_valid', 'membership', 'axis', 'rest_position'),
    'pbd_surface_growth': _naming('growth_material', 'triangles'),
    'pbd_surface_slider': _naming('slider_face, slider_weights', 'triangles', 'points'),
    'pbd_thermal_strain': _naming('plastic_rest_length', 'endpoints'),
    'pbd_volume_relaxation': _naming('relaxation_material_volume', 'endpoints'),
})


def _dihedral_constants(sim, options, constants):
    """The constants of ``pbd_dihedral`` by the operator's rules: iterations an integer >= 0; hinges an integer
    (hinge, 4) table of nodes; constraint_valid booleans and rest_angle real values, both broadcast to
    (env, hinge), rest_angle finite on the hinges constraint_valid enables (the operator checks the hinges whose
    four nodes are also valid; node validity can change, so every enabled hinge is checked).

    The wiring passes rest_angle in the step precision and broadcast to (env, hinge), so a float64 table on a
    float32 Sim or one (hinge,) table for every environment is taken, as the documentation says."""
    term = 'pbd_dihedral'
    if 'iterations' in constants:
        attach.count('pbd', term, 'iterations', constants['iterations'])
    if 'hinges' not in constants:
        return
    hinges = attach.constant('pbd', term, 'hinges', constants['hinges'], integer=True, ndim=2, width=4)
    nnode = None if options is None else np.shape(options.position)[1]
    if nnode is not None and hinges.size and ((hinges < 0) | (hinges >= nnode)).any():
        index = tuple(int(i) for i in np.argwhere((hinges < 0) | (hinges >= nnode))[0])
        raise OptionsError(f'pbd Options.terms: {term} hinges: expected node indices 0..{nnode - 1}; entry {index} '
                           f'is {hinges[index]}')
    shape = (sim._data.nenv, len(hinges))
    valid = True
    if 'constraint_valid' in constants:
        try:
            valid = np.asarray(constants['constraint_valid'])
        except (TypeError, ValueError):
            valid = np.asarray(None)
        if valid.dtype != np.bool_:
            raise OptionsError(f'pbd Options.terms: {term} constraint_valid: expected booleans, got dtype '
                               f'{valid.dtype}')
        try:
            valid = np.broadcast_to(valid, shape)
        except ValueError:
            raise OptionsError(f'pbd Options.terms: {term} constraint_valid: expected booleans broadcastable to '
                               f'{shape}, got shape {valid.shape}') from None
    if 'rest_angle' in constants:
        attach.constant('pbd', term, 'rest_angle', constants['rest_angle'], attach.FINITE, shape=shape, env=True,
                        where=valid)


class Solver(attach.Solver):
    """Handle of the attached PBD advance: step state, the ``enabled`` mask and carried fields, by name.

    ``Options.attach`` builds the handle; reach it with ``sim.solver('pbd')``.

    Parameters
    ----------
    sim : Sim
        The simulation the topic is attached to.
    options : Options
        The PBD options that were attached.
    """

    topic = 'pbd'
    OPERATORS = OPERATORS
    TERM_IDENTITY = TERM_IDENTITY
    # {term: check(sim, options, constants)}: the constant checks of check_constants (attach and Sim.configure), by
    # the rules of the operators: iteration counts are integers >= 0, the strain-limit edge parameters are finite
    # and >= 0 on the edges constraint_valid enables, the dihedral hinges, masks and rest angles as
    # _dihedral_constants says.
    CONSTANT_CHECKS = MappingProxyType({**attach.checks('pbd', {
        'pbd_shape_matching': {'iterations': ('count', {})},
        'pbd_strain_limit': {'iterations': ('count', {}),
                             **{name: (attach.FINITE_NONNEGATIVE, {'where': 'constraint_valid'})
                                for name in ('rest_length', 'compression', 'stretch')}},
    }), 'pbd_dihedral': _dihedral_constants})

    def __init__(self, sim, options):
        super().__init__(sim, options)
        real = np.dtype(np.float32) if sim._device == 'trn' else np.dtype(sim._data.dtype)
        kinds = dict(real=real, int=np.dtype(np.int64), bool=np.dtype(np.bool_))
        self.fields = MappingProxyType({
            **{spec.name: (field_shapes(spec, options.plan)[0], kinds[spec.kind]) for spec in ports.FIELDS},
            'enabled': ((), kinds['bool']),
            **{name: (value.shape[1:], value.dtype) for name, value in _carried(options, real).items()},
        })
        self._carried = tuple(options.carried or ())

    def read(self, *fields, env_ids=None):
        """PBD step state by name (every field when none is named), for all or the given environments.

        A field is named as ``read`` lists it or with the ``pbd_`` prefix of the step extension;
        the result uses the names given. ``enabled`` is the per-environment mask of the advance; the
        fields of ``Options(carried=...)`` are read by the same names.

        Parameters
        ----------
        *fields : str
            Field names out of ``self.fields``, with or without the ``pbd_`` prefix; none reads them all.
        env_ids : sequence of int, optional
            Environments to read; None (default) reads all.

        Returns
        -------
        dict of str to ndarray
            Each field, environment axis first.

        Raises
        ------
        ValueError
            A name is not a field.
        """
        names = tuple(dict.fromkeys(fields)) or tuple(self.fields)
        plain = {name: name[len('pbd_'):] if name not in self.fields and name.startswith('pbd_') else name
                 for name in names}
        unknown = [name for name in names if plain[name] not in self.fields]
        if unknown:
            raise ValueError(f'pbd solver: unknown field {", ".join(unknown)}')
        state = step_pbd.read_state(self._sim)
        sim = self._sim
        for name in {*plain.values()} & {'enabled', *self._carried}:
            key = step_pbd._key(name)
            state[name] = sim.read(key)[key] if sim._adapter else getattr(sim._data, key).copy()
        if env_ids is None:
            return {name: state[plain[name]] for name in names}
        ids = self._sim._env_ids(env_ids)
        return {name: state[plain[name]][ids] for name in names}

    def write(self, env_ids=None, **fields):
        """Change family masks (``<family>_valid``), the ``enabled`` mask, the ``schedule`` or carried fields.

        Every write replaces the field for the whole batch. A carried field (``Options(carried=...)``,
        named with or without the ``pbd_`` prefix) keeps its shape and stored dtype. Every field is checked
        before any is stored, so a refused write changes nothing.

        Parameters
        ----------
        env_ids : None
            Must be None: a write replaces every environment.
        **fields : ndarray
            New values of ``<family>_valid``, ``enabled``, ``schedule`` or carried fields, by name.

        Raises
        ------
        NotImplementedError
            ``env_ids`` is given, or a name is none of the writable fields.
        ValueError
            An array has the wrong shape or dtype.
        """
        if env_ids is not None:
            raise NotImplementedError('pbd solver: write replaces masks for the whole batch; env_ids is not available')
        plain = {name: name[len('pbd_'):] if name.startswith('pbd_') and name[len('pbd_'):] in self._carried else name
                 for name in fields}
        carried = {step_pbd._key(plain[name]): value for name, value in fields.items() if plain[name] in self._carried}
        fields = {name: value for name, value in fields.items() if plain[name] not in self._carried}
        other = sorted(set(fields) - {*_MASKS, 'enabled', 'schedule'})
        if other:
            raise NotImplementedError(f'pbd solver: write changes only {", ".join(_MASKS)}, enabled, schedule '
                                      f'and the carried fields; not writable: {", ".join(other)}')
        families = {name[:-len('_valid')]: value for name, value in fields.items() if name in _MASKS}
        # the carried fields are checked before the masks are stored (set_activity checks all of its own first),
        # so a refused write changes nothing
        attach.check_state(self._sim, **carried)
        if fields:
            step_pbd.set_activity(self._sim, schedule=fields.get('schedule'), enabled=fields.get('enabled'),
                                  **families)
        if carried:
            attach.write_state(self._sim, **carried)

    def reset(self, env_ids=None):
        """Restore environments to their initial state, PBD state and carried fields included.

        Parameters
        ----------
        env_ids : sequence of int, optional
            Environments to reset; None (default) resets all.
        """
        step_extension.reset(self._sim, env_ids)
