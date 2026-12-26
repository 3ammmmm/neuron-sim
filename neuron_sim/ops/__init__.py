"""Operators: every feature of the engine, callable by name.

An operator is one feature: a NumPy reference, a handwritten NKI kernel, or both, with the tables
and host code that belong to it. The simulation step uses some operators; all of them can be
called on their own from here.

List them::

    import neuron_sim as ns

    ns.ops.topics()                       # ('actuation', 'cable', 'cloth', ...)
    print(ns.ops.list("pbd"))             # one line per operator: name, topic, status, pattern, summary
    ns.ops.names("pbd")                   # the same names as a plain tuple
    ns.ops.find("heat")                   # search names and summaries

Inspect one. This reads a generated table and imports no feature code::

    op = ns.ops.get("pbd_velocity_recovery")     # or "pbd.pbd_velocity_recovery"
    print(op)                                    # summary, pattern, devices, status, arguments and results
    op.inputs, op.outputs, op.devices, op.status, op.verified

Call it on the reference. This needs NumPy only::

    velocity = ns.ops.run("pbd_velocity_recovery", dt, before, after, inv_mass, valid)
    velocity = op(dt, before, after, inv_mass, valid)                 # the same call
    function = ns.ops.reference("pbd_velocity_recovery")              # the reference function itself

Call it in the simulator. This runs the kernel in the NKI simulator and needs the ``nki`` package::

    velocity = ns.ops.run("pbd_velocity_recovery", dt, before, after, inv_mass, valid, device="simulator")

Call it on the chip. This needs the NKI toolchain and a Trainium device::

    velocity = ns.ops.run("pbd_velocity_recovery", dt, before, after, inv_mass, valid, device="trainium")

The arguments are the native arguments of the function behind the operator on that device.
``ns.ops.signature(name, device)`` shows them. Where the reference and the kernel take different
arguments, the declaration says so (``op.signature_match``).

What a device call does depends on the operator's pattern, ``op.invocation``:

``entry``      the kernel has an array-level function; it is called as it is.
``prepared``   the kernel is prepared from the arrays, built and simulated; returns ``{output: array}``.
``segment``    a stage of the simulation step: ``ns.ops.run(name, model, data, device=...)``.
``schedule``   a fixed sequence of stages, called like a segment.
``resident``   a composition that stays on the device: ``ns.ops.run(name, model, data, device="trainium")``.
``ports``      the kernel has no array-level function. Build it and launch it port by port::

                   kernel = ns.ops.build("drive_power", nu=nu, nv=nv, group_slots=slots)
                   tiles = ns.ops.launch(kernel, device="simulator", **ports)

``emitter``, ``host``, ``reference``: no kernel call; the error message says what to use instead.

Without the NKI toolchain everything above still lists and inspects, and the NumPy references
run. A call that needs a kernel raises ``ToolchainMissing``. A call an operator does not offer
raises ``DeviceUnavailable``. An unknown name raises ``MissingOperator``. No device ever
substitutes for another.

Status. ``op.status`` is the strongest check the feature's code has passed: ``"chip"`` (verified on
Trainium by a test), ``"simulator"`` (its kernel was verified in the NKI simulator, not on Trainium) or
``"reference"`` (reference only). ``op.verified`` says the same in words; a ``"reference"`` unit that is host
code with no kernel reads ``"host code, no kernel"``, and one with a kernel but no reference reads ``"kernel not
verified, no reference"``. Running an operator never changes
its status. Calling an ``entry``, ``prepared`` or ``ports`` operator with ``device="trainium"`` uses the
standalone device launch of ``neuron_sim.runtime.executor``, which is not verified on Trainium.

Names. A segment name with leading underscores names the unit without them: ``"_chol"`` and
``"chol"`` are the same operator wherever a name is taken.

Internal operators. ``internal=True`` marks building blocks: helpers that other operators are made
of. They are found and called by name like any other operator. They are left out of ``list``,
``names`` and ``find`` unless ``internal=True`` is passed.
"""

from neuron_sim.ops.operator import Operator, Use
from neuron_sim.ops.registry import (
    DeviceUnavailable,
    Listing,
    MissingOperator,
    ToolchainMissing,
    build,
    device_entry,
    entry,
    find,
    get,
    label,
    launch,
    list,  # noqa: A004
    locate,
    names,
    of_sim,
    own_module,
    provide,
    reference,
    run,
    signature,
    topics,
    unit_of,
)

__all__ = [
    'DeviceUnavailable', 'Listing', 'MissingOperator', 'Operator', 'ToolchainMissing', 'Use',
    'build', 'device_entry', 'entry', 'find', 'get', 'label', 'launch', 'list', 'locate', 'names', 'of_sim',
    'own_module', 'provide', 'reference', 'run', 'signature', 'topics', 'unit_of',
]
