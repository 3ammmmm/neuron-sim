"""Read-only Data contract; publication metadata lives outside Sim.

State rows are logical environment IDs. View axes are ordered selections,
not paired indices. Contact slot identity expires at every new version.
"""

from neuron_sim.types import Binding

STAGES = ()
VERSION = ('generation', 'frame')
BODY_FIELDS = ('xpos', 'xquat', 'cvel')
CONTACT_FIELDS = ('contact_cand', 'contact_geom', 'contact_dist', 'contact_includemargin',
                  'contact_pos', 'contact_frame')
STATE_AXES = {
    'time': ('env',), 'qpos': ('env', 'nq'), 'qvel': ('env', 'nv'),
    'xpos': ('env', 'body', 3), 'xquat': ('env', 'body', 4), 'cvel': ('env', 'body', 6),
    'contact_cand': ('env', 'slot'), 'contact_geom': ('env', 'slot', 2),
    'contact_dist': ('env', 'slot'), 'contact_includemargin': ('env', 'slot'),
    'contact_pos': ('env', 'slot', 3), 'contact_frame': ('env', 'slot', 3, 3),
}
VIEW_AXES = {
    **{name: axes for name, axes in STATE_AXES.items() if name not in ('qpos', 'qvel')},
    **{name + suffix: ('env', 'joint', name + '_width')
       for name in ('qpos', 'qvel') for suffix in ('', '_valid', '_adr')},
    'body_valid': ('env', 'body'), 'contact_valid': ('env', 'slot'),
    **{name: ('env',) for name in (*VERSION, 'ready', 'committed', 'env_ids')},
    'joint_ids': ('joint',), 'body_ids': ('body',), 'slot_ids': ('slot',),
}
BINDING = Binding('batch_view_step', tuple(STATE_AXES), ())
