"""Static material and local-anchor tables for cloth_rigid_ports."""

from dataclasses import dataclass

import numpy as np

from neuron_sim.cloth.core.cloth_step_state import ClothModel
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cloth_attachment_binding",
    summary="Static material and local-anchor tables for cloth-to-rigid attachments.",
    reference=(),
    kernel=(),
    static=(),
    host=("FaceId", "SeamId", "AttachmentId", "AnchorId", "BodySlot", "Anchor", "Attachment",
          "AttachmentBinding", "bind"),
    device_entry=None,
    status="reference",
    internal=False,
)


def _index(value):
    if (not isinstance(value, (int, np.integer)) or isinstance(value, bool)
            or not 0 <= int(value) < 2**31):
        raise ValueError('expected a nonnegative int32 index')
    return int(value)


@dataclass(frozen=True)
class _Id:
    value: int

    def __post_init__(self):
        _index(self.value)


class FaceId(_Id):
    pass


class SeamId(_Id):
    pass


class AttachmentId(_Id):
    pass


class AnchorId(_Id):
    pass


class BodySlot(_Id):
    pass


@dataclass(frozen=True)
class Anchor:
    anchor_id: AnchorId
    body: BodySlot
    local_offset: tuple[float, float, float]


@dataclass(frozen=True)
class Attachment:
    attachment_id: AttachmentId
    face: FaceId
    anchor: AnchorId
    weights: tuple[float, float, float]
    stiffness: float
    damping: float
    seam: SeamId | None = None


@dataclass(frozen=True, eq=False)
class AttachmentBinding:
    """Material faces and seam sides are not live node or face slots.

    attachment_anchor indexes the anchor table; attachment_face and
    attachment_seam are material IDs resolved by the exchange each frame.
    """

    model: ClothModel
    nbody: int
    faces: np.ndarray
    seam_sides: np.ndarray
    anchor_id: np.ndarray
    body: np.ndarray
    local_offset: np.ndarray
    attachment_id: np.ndarray
    attachment_face: np.ndarray
    attachment_seam: np.ndarray
    attachment_anchor: np.ndarray
    weights: np.ndarray
    stiffness: np.ndarray
    damping: np.ndarray

    def links(self, env_id, *, active=None):
        """Build attachment inputs. Unspecified attachments default to on.

        Supply the current switches keyed by AttachmentId, scalar or per row.
        Neither seam history nor last frame's active_id is an attachment switch.
        """
        env_id = np.asarray(env_id)
        if env_id.ndim != 1 or env_id.dtype.kind not in 'iu' or len(np.unique(env_id)) != len(env_id):
            raise ValueError('expected unique environment IDs')
        enabled = np.ones((len(env_id), len(self.attachment_id)), bool)
        if active is not None:
            slots = {AttachmentId(key): slot for slot, key in enumerate(self.attachment_id)}
            for key, mask in active.items():
                if key not in slots:
                    raise ValueError('unknown attachment ID')
                mask = np.asarray(mask)
                if mask.dtype != np.bool_ or mask.shape not in ((), env_id.shape):
                    raise ValueError('expected boolean attachment switch per environment')
                enabled[:, slots[key]] = mask
        return dict(env_id=env_id.copy(), attachment_id=np.broadcast_to(self.attachment_id, enabled.shape),
                    active=enabled, attachment_face=self.attachment_face, attachment_seam=self.attachment_seam,
                    body=self.body[self.attachment_anchor], local_offset=self.local_offset[self.attachment_anchor],
                    weights=self.weights, stiffness=self.stiffness, damping=self.damping)


def _ref(key, kind, size=2**31):
    if type(key) is not kind or int(key.value) >= size:
        raise ValueError(f'invalid {kind.__name__} reference')
    return int(key.value)


def bind(model: ClothModel, nbody, anchors, attachments) -> AttachmentBinding:
    """Compile one unbatched declaration; input order defines each table's slots."""
    nbody = _index(nbody)
    anchors, attachments = tuple(anchors), tuple(attachments)
    dtype = model.reference.dtype

    def indices(values):
        result = np.array(values, np.int32)
        result.setflags(write=False)
        return result

    def real(values, *tail):
        result = np.array(values, dtype) if values else np.empty((0, *tail), dtype)
        if result.shape != (len(values), *tail) or not np.isfinite(result).all():
            raise ValueError('invalid real field')
        result.setflags(write=False)
        return result

    anchor_id = indices([_ref(item.anchor_id, AnchorId) for item in anchors])
    attachment_id = indices([_ref(item.attachment_id, AttachmentId) for item in attachments])
    for ids in (anchor_id, attachment_id):
        if len(np.unique(ids)) != len(ids):
            raise ValueError('duplicate ID within table')
    slots = {int(key): slot for slot, key in enumerate(anchor_id)}
    targets = [_ref(item.anchor, AnchorId) for item in attachments]
    if any(key not in slots for key in targets):
        raise ValueError('unknown anchor ID')
    weights = real([item.weights for item in attachments], 3)
    stiffness = real([item.stiffness for item in attachments])
    damping = real([item.damping for item in attachments])
    if np.any((weights < 0) | (weights > 1)) or np.any(abs(weights.sum(axis=1) - 1) > 3 * np.finfo(dtype).eps):
        raise ValueError('invalid barycentric weights')
    if np.any(stiffness < 0) or np.any(damping < 0):
        raise ValueError('negative attachment coefficient')
    return AttachmentBinding(
        model, nbody, indices(model.binding.initial.faces), indices(model.binding.seam_sides), anchor_id,
        indices([_ref(item.body, BodySlot, nbody) for item in anchors]),
        real([item.local_offset for item in anchors], 3), attachment_id,
        indices([_ref(item.face, FaceId, model.nface) for item in attachments]),
        indices([-1 if item.seam is None else _ref(item.seam, SeamId, model.nseam) for item in attachments]),
        indices([slots[key] for key in targets]), weights, stiffness, damping,
    )
