"""Reset transaction, not a forward stage.

env_ids are zero-based Data rows (None: all). The last request per row
wins, including both optional overrides. Model defaults or a keyframe, or
same-row initial integration state, precede the request-order overrides.
Only the fixed constraint prefix has static owners. Derived fields receive
their layout fills; forward must rebuild them before consumption. Ray and
render buffers and unlisted extension fields are outside the transaction.
"""

from neuron_sim.runtime import layout, layout_constraint, layout_contact, layout_tendon_path
from neuron_sim.types import Binding

STAGES = ()
STATE = tuple(spec.name for spec in layout.FIELDS if spec.stage == 'state')
DIAGNOSTICS = ('flags', 'overflow_count', 'solver_niter')
FIXED = ('efc_type', 'efc_id')
KEYFRAME = (('qpos', 'key_qpos'), ('qvel', 'key_qvel'), ('act', 'key_act'), ('ctrl', 'key_ctrl'),
            ('time', 'key_time'), ('mocap_pos', 'key_mpos'), ('mocap_quat', 'key_mquat'))
DERIVED = tuple(spec.name for spec in layout.FIELDS if spec.stage in ('pos', 'vel', 'acc', 'sensor')) + tuple(
    spec.name for module in (layout_constraint, layout_contact, layout_tendon_path) for spec in module.FIELDS
    if spec.name not in FIXED + DIAGNOSTICS
)
FIELDS = STATE + DIAGNOSTICS + FIXED + DERIVED
REQUEST = ('env_ids', 'initial', 'keyframe', 'qpos_override', 'qvel_override')
RECEIPT = ('selected', 'request_index')
EMPTY_STEP = ('queued_step', 'source_step')


def binding(history_fields=()):
    """Opt in extension arrays individually, including cursors, lengths and valid bits."""
    if isinstance(history_fields, str):
        raise TypeError('expected a sequence of history field names')
    history = tuple(history_fields)
    reserved = set(layout.table(None)) | set(REQUEST + RECEIPT)
    if len(set(history)) != len(history) or any(not isinstance(name, str) or name in reserved for name in history):
        raise ValueError('history fields must be distinct extension names')
    ports = FIELDS + history
    return Binding('indexed_reset_step', ports + REQUEST, ports + RECEIPT)


BINDING = binding()
