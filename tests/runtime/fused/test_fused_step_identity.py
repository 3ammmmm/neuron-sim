"""The shared ``nc_transpose`` identity in the fused step's SBUF bound.

A stream with any Tensor-engine instruction needs a 512 B fp32 identity per partition beside its slots. The
step's allocation counts it, packs the slots when they no longer fit beside it, and refuses the step when
even the packed slots do not.
"""

import numpy as np
import pytest

from neuron_sim.runtime import loader, plan
from tests.runtime.fused.test_fused_step import validation

IDENTITY = 512


@pytest.fixture(autouse=True)
def enable_fusion():
    with plan.fused():
        yield


class StandIn:
    """The parts of a step context ``_allocation`` reads; records each ``compact`` flag it is asked for.

    ``allocation`` returns ``slot_bytes`` unpacked when not asked to pack (the step only does that when the
    slots fit), else ``packed`` bytes with one offset per slot. ``peak`` is the live working set; it defaults
    to ``slot_bytes`` (no slot reused), which a real context never exceeds.
    """

    def __init__(self, slot_bytes, tensor, packed=None, peak=None):
        self.instructions = dict.fromkeys(('Tensor', 'Vector', 'Scalar', 'GpSimd', 'DMA'), 0)
        self.instructions['Tensor'] = tensor
        self.instructions['Vector'] = 7
        self.slot_bytes = slot_bytes
        self.packed = slot_bytes if packed is None else packed
        self.peak = slot_bytes if peak is None else peak
        self.calls = []

    def allocation(self, *, compact=False):
        self.calls.append(compact)
        if compact:
            return self.packed, (0, 0)
        return self.slot_bytes, None


@pytest.mark.simulator
@pytest.mark.parametrize('spare', [0, 1, IDENTITY, 4096])
def test_no_tensor_instruction_is_unchanged(spare):
    """Without Tensor instructions no identity is counted and the slots stay unpacked up to capacity."""
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.runtime.fused import fused_step

    cx = StandIn(_conv.CAPACITY - spare, tensor=0)
    assert fused_step._allocation(cx) == (_conv.CAPACITY - spare, None, 0)
    assert cx.calls == [False]
    assert cx.instructions['Tensor'] == 0 and cx.instructions['Vector'] == 7


@pytest.mark.simulator
def test_no_tensor_instruction_keeps_message():
    """Without Tensor instructions the refusal reads exactly as it did before the identity was counted."""
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.runtime.fused import fused_step

    fits = StandIn(_conv.CAPACITY + 100, tensor=0, packed=_conv.CAPACITY)
    assert fused_step._allocation(fits) == (_conv.CAPACITY, (0, 0), 0)
    assert fits.calls == [True]
    too_big = StandIn(_conv.CAPACITY + 100, tensor=0, packed=_conv.CAPACITY + 1)
    with pytest.raises(_conv.CapacityError) as caught:
        fused_step._allocation(too_big)
    assert str(caught.value) == f'{_conv.CAPACITY + 1} bytes/partition exceeds {_conv.CAPACITY}'


@pytest.mark.simulator
@pytest.mark.parametrize('spare', [IDENTITY, IDENTITY + 1, 4096])
def test_room_for_the_identity_stays_unpacked(spare):
    """With Tensor instructions and 512 B to spare, the identity is counted and the slots stay unpacked."""
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.runtime.fused import fused_step
    from neuron_sim.solver.newton import hessian_matrix_engine

    assert hessian_matrix_engine.IDENTITY_BYTES == IDENTITY
    cx = StandIn(_conv.CAPACITY - spare, tensor=3)
    assert fused_step._allocation(cx) == (_conv.CAPACITY - spare, None, IDENTITY)
    assert cx.calls == [False]
    assert cx.instructions['Tensor'] == 3


@pytest.mark.simulator
@pytest.mark.parametrize('spare', [0, 1, IDENTITY - 1])
def test_too_close_to_capacity_packs(spare):
    """Slots within 512 B of capacity are packed; a packed size that fits beside the identity is accepted."""
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.runtime.fused import fused_step

    for packed in (_conv.CAPACITY - IDENTITY, _conv.CAPACITY // 2):
        cx = StandIn(_conv.CAPACITY - spare, tensor=1, packed=packed)
        assert fused_step._allocation(cx) == (packed, (0, 0), IDENTITY)
        assert cx.calls == [True]


@pytest.mark.simulator
@pytest.mark.parametrize('spare', [0, 1, IDENTITY - 1])
def test_packed_without_room_is_refused(spare):
    """When even the packed slots leave less than 512 B, the refusal names the identity."""
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.runtime.fused import fused_step

    packed = _conv.CAPACITY - IDENTITY + 1
    cx = StandIn(_conv.CAPACITY - spare, tensor=1, packed=packed)
    with pytest.raises(_conv.CapacityError) as caught:
        fused_step._allocation(cx)
    assert cx.calls == [True]
    assert str(caught.value) == (f'{packed + IDENTITY} bytes/partition, the nc_transpose identity included, '
                                 f'exceeds {_conv.CAPACITY}')


@pytest.mark.simulator
@pytest.mark.parametrize('tensor', [0, 1])
def test_live_fit_with_packing_overflow_is_a_packing_error(tensor):
    """Live tiles that fit beside the identity but a placement that does not: a PackingError with the excess."""
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.runtime.fused import fused_step

    identity = IDENTITY if tensor else 0
    packed = _conv.CAPACITY - identity + 37
    cx = StandIn(_conv.CAPACITY + 100, tensor=tensor, packed=packed, peak=_conv.CAPACITY - identity)
    with pytest.raises(_conv.PackingError) as caught:
        fused_step._allocation(cx)
    assert caught.value.excess == 37
    beyond = StandIn(_conv.CAPACITY + 100, tensor=tensor, packed=packed, peak=_conv.CAPACITY - identity + 1)
    with pytest.raises(_conv.CapacityError) as plain:
        fused_step._allocation(beyond)
    assert not isinstance(plain.value, _conv.PackingError)


@pytest.mark.simulator
def test_workspace_packs_beside_the_identity():
    """A real step workspace whose two slots never overlap in time shares their space to fit the identity."""
    from neuron_sim.primitives import matvec as _matvec
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.runtime.fused import fused_step

    cx = _matvec.Workspace(1)
    first = cx.temp(1, 40000)
    cx.release(first)
    cx.temp(1, (_conv.CAPACITY - 160000) // 4 - 10)
    assert _conv.CAPACITY - IDENTITY < cx.slot_bytes <= _conv.CAPACITY
    assert fused_step._allocation(cx) == (cx.slot_bytes, None, 0)
    cx.instructions['Tensor'] += 1
    size, offsets, identity = fused_step._allocation(cx)
    assert (size, offsets, identity) == (160000, (0, 0), IDENTITY)


@pytest.mark.simulator
@pytest.mark.parametrize('matrix_engine_hessian', [False, True])
def test_humanoid_reports_the_identity(matrix_engine_hessian):
    """A real step counts the identity exactly when its stream has Tensor instructions, and still fits."""
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.runtime.fused import fused_step
    from neuron_sim.solver.newton import hessian_matrix_engine

    source = validation('humanoid')
    source.opt.iterations, source.opt.ls_iterations = 1, 3
    model = loader.put_model(source).cast(np.float32)
    kernel = fused_step.build(model, matrix_engine_hessian=matrix_engine_hessian)
    report = kernel.footprint
    assert report['identity_bytes'] == (IDENTITY if kernel.instructions['Tensor'] else 0)
    assert report['sbuf_bytes'] + report['identity_bytes'] <= _conv.CAPACITY == report['capacity']
    assert fused_step.footprint(model, matrix_engine_hessian=matrix_engine_hessian) is report
    if matrix_engine_hessian and hessian_matrix_engine.applies(model):
        assert kernel.matrix_engine_hessian
        assert report['identity_bytes'] == IDENTITY
