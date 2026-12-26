"""CPU-only trn2 regression for model-specific motion kernels."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import prod
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import patch

import numpy as np
import pytest

from tests.support.chip_probe import resources

if TYPE_CHECKING:
    # Annotations only: the tests import the runtime module lazily, inside the cases that compile.
    from neuron_sim.runtime import conv as _conv

MODELS = {
    "kinematics": ("pendula", "humanoid", "quadruped"),
    "com_pos": ("pendula", "humanoid"),
    "camlight": ("pendula", "humanoid"),
}


@pytest.fixture(autouse=True)
def stages(monkeypatch):
    from tests.support import kernel_contract_checks as _testing

    monkeypatch.setitem(_testing.STAGES, "com_pos", ("mj_kinematics",))
    monkeypatch.setitem(_testing.STAGES, "camlight", ("mj_kinematics", "mj_comPos"))


@dataclass(frozen=True)
class Artifact:
    neff: Path
    inputs: tuple
    outputs: tuple
    stats: dict


@dataclass(frozen=True)
class Record:
    name: str
    kernel: _conv.Kernel
    data: object
    declaration: dict
    artifact: Artifact


def _compile(kernel):
    from nki.compiler import driver

    compile_neff = driver._compile_bir_to_neff
    captures = []

    def observe(graph, options, inputs):
        args = (*options.neuronx_cc_args, "--internal-print-after=coloring_allocator_sb")
        compiled = compile_neff(graph, replace(options, neuronx_cc_args=args), inputs)
        assert compiled.target == "trn2"
        folder = Path(options.artifacts_dir)
        assert Path(compiled.neff_path) == folder / "kernel.neff"
        specs = tuple((spec.name, tuple(spec.shape), str(spec.dtype)) for spec in compiled.input_specs)
        outputs = tuple((tuple(spec.shape), str(spec.dtype)) for spec in compiled.output_specs)
        captures.append(Artifact(Path(compiled.neff_path), specs, outputs, resources(folder)))
        return compiled

    with patch.object(driver, "_compile_bir_to_neff", observe):
        report = kernel.compile()
    artifact, = captures
    assert Path(report["neff"]) == artifact.neff == Path(report["artifacts"]) / "kernel.neff"
    assert report["seconds"] > 0 and sum(report["compiled_opcodes"].values()) > 0
    return artifact


def _check(record, binding):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    kernel, data, artifact = record.kernel, record.data, record.artifact
    assert _testing.instruction_report(kernel) == record.declaration, record.name
    assert (kernel.segment, kernel.G) == (binding.segment, 1)
    assert (kernel.reads, kernel.writes) == (binding.reads, binding.writes)
    reads = tuple(name for name in binding.reads if getattr(data, name).size)
    writes = tuple(name for name in binding.writes if getattr(data, name).size)
    assert (kernel.reads if kernel.input_names is None else kernel.input_names) == reads
    assert kernel.output_names == writes

    def shape(name):
        tail = getattr(data, name).shape[1:]
        if binding.segment == "kinematics":
            tail = (tail[0], prod(tail[1:]))
        return (128, 1, *tail)

    assert kernel.shapes == tuple(map(shape, reads))
    assert kernel.dtypes == (np.float32,) * len(reads)
    args = ("first", "second", "third")[:len(reads)] if binding.segment == "kinematics" else reads
    expected = tuple((arg, shape(name), "float32") for arg, name in zip(args, reads, strict=True))
    assert artifact.inputs == expected, "compiled input binding"
    assert artifact.outputs == tuple((shape(name), "float32") for name in writes)
    stats = artifact.stats
    assert artifact.neff.stat().st_size == stats["neff_bytes"] > 0
    assert 0 < stats["sbuf_bytes_per_partition"] <= kernel.sbuf_peak <= _conv.CAPACITY
    assert stats == resources(artifact.neff.parent)
    for counts in (kernel.instructions, stats["instructions"]):
        assert set(counts) == {"Vector", "Scalar", "Tensor", "GpSimd", "DMA"}
        assert all(type(count) is int and count >= 0 for count in counts.values())
        assert counts["Vector"] > 0 and counts["DMA"] > 0


@pytest.mark.compiled
@pytest.mark.parametrize("module", MODELS)
def test_compile_model_switch_and_reject_mismatch(module):
    from tests.support import kernel_contract_checks as _testing

    module = _testing._module(module)
    binding = module.BINDING
    names = MODELS[binding.segment]
    records = []
    for name in (*names, names[0]):
        model, data = _testing.fixture(binding.segment, name, 7, 41)
        kernel = module.build(model)
        assert module.sbuf_bytes(model) == kernel.sbuf_peak
        records.append(Record(name, kernel, data, _testing.instruction_report(kernel), _compile(kernel)))

    for record in records:
        _check(record, binding)
    assert len({record.artifact.neff for record in records}) == len(records)
    assert len({record.kernel.sbuf_peak for record in records}) == len(names)
    first, repeat = records[0], records[-1]
    assert repeat.declaration == first.declaration
    for key in ("instructions", "sbuf_bytes_per_partition"):
        assert repeat.artifact.stats[key] == first.artifact.stats[key]

    other = records[1].artifact
    assert first.artifact.inputs != other.inputs
    with pytest.raises(AssertionError, match="compiled input binding"):
        _check(replace(first, artifact=other), binding)


@pytest.mark.simulator
@pytest.mark.parametrize(("segment", "name"), [(segment, name)
                                               for segment, names in MODELS.items() for name in names])
def test_model_against_reference(segment, name):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_against_reference(segment, name, 7, 1, 41)
