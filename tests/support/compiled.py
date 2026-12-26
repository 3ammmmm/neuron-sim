"""Compile an NKI kernel for trn2 without a device and run the compiled program in the compiler's simulation.

nki 0.8.0 has no public "compile only" call: nki.execute() compiles AND runs on hardware, and it recompiles on
every call. This helper drives the same internal steps nki.execute() uses and stops before the hardware::

    from tests.support import compiled

    neff_path, outs = compiled.compile_trn2(kernel, *numpy_inputs, simulate_compiled=True)

Why the compiler-side simulation matters: nki.simulate computes activation functions with host maths (reciprocal
comes out at 0.5 ULP). The compiler-side simulation runs the lowered program and models the Scalar-engine tables
(reciprocal 25 ULP on [1e-6, 1e6]), exact integer divide, and it rejects reads of uninitialised memory. It is
still a simulation: it is not a run on the chip.

Toolchain pin. This module depends on private names of nki 0.8.0 and neuronx-cc 2.29. If the pin moves and a
name below is missing, fix THIS file, not the kernels or the tests:

- ``nki._standalone.execute._resolve_framework_and_get_kernel_frontend``
- ``nki.compiler.driver._build_nki_return_value``, ``_compile_bir_to_neff``, ``_tensor_inputs``
- ``nki.compiler.ncc_driver.copy_to_outputs``
- ``nki.framework.compiled.compile_kernel_to_nir``
- on the resolved kernel: ``_bind_args``, ``_compile_opts`` and the option fields ``artifacts_dir``,
  ``output_path``, ``enable_simulation`` (tests also extend ``neuronx_cc_args``)
- on the compiled program: ``prepare_outputs``, ``birsim_outputs``, ``output_specs``
- ``nki._config.neuron_cc_flags`` (``compiled_launch``, ``_compiled_launch``)
- the environment variables ``NEURON_PLATFORM_TARGET_OVERRIDE``, ``NEURON_LOGICAL_NC_CONFIG``,
  ``NKI_LNC1_SHARED_HBM``
- neuronx-cc output files: ``sg00/instruction_stats.txt``, ``sg00/bir_debug.*after-coloring_allocator_sb*.json``,
  ``sg00/bir_debug.*after-hbm_usage*.json``, ``sg00/value_output_<n>-birsim.npy``, ``sg00/act_info.json``
- neuronx-cc program ``starfish/bin/walrus_driver`` with its ``bir_sim`` pass, and the tables
  ``pwp/pwp_bin_trainium/act_info.json`` and ``dve/dve_bin_gen3/dve_info.json``

The toolchain is imported on first use, not when this module is imported. Without it, the first use raises
``ToolchainMissing`` (an ``ImportError``); a test that uses this module carries the ``compiled`` marker, which is
meant to skip it on a machine without the toolchain. A toolchain that is installed but lacks one of the names
above raises ``RuntimeError`` instead, so that a moved pin is not mistaken for a missing toolchain. The private
names are bound as globals of this module at first use; ``_compile_bir_to_neff`` is the one tests replace to add
compiler flags or to observe the compiled program, and ``compile_trn2`` calls whatever is bound under that name.

``fresh()`` returns a private copy of this module whose toolchain names are bound at that moment, which is what
loading the helper anew gave the tests it was written for: a replacement installed on
``nki.compiler.driver._compile_bir_to_neff`` before the call is the one the copy uses, and assignments to the copy
stay in the copy. ``namespace()`` gives the same as a dictionary.

Nothing in this module has been executed in this repository.
"""
import json
import os
import subprocess
import sys
import tempfile
from collections import Counter
from dataclasses import replace
from importlib import import_module
from importlib.util import find_spec, module_from_spec, spec_from_file_location
from inspect import signature
from pathlib import Path
from time import perf_counter

import numpy as np

_TOOLCHAIN_NAMES = ('_resolve_framework_and_get_kernel_frontend', '_build_nki_return_value', '_compile_bir_to_neff',
                    '_tensor_inputs', 'copy_to_outputs', 'compile_kernel_to_nir')
_PIN = 'tests/support/compiled.py depends on private names of nki 0.8.0 and neuronx-cc 2.29'


class ToolchainMissing(ImportError):
    """The device compiler (nki with neuronx-cc) is not installed."""


def available():
    """Whether nki and neuronx-cc can be found. Nothing is imported."""
    return find_spec('nki') is not None and find_spec('neuronxcc') is not None


def _load_toolchain():
    """Import the toolchain and bind its private names as globals of this module.

    A name that is already bound is kept, so a replacement a test installed under it is not overwritten.
    """
    scope = globals()
    if all(name in scope for name in _TOOLCHAIN_NAMES):
        return
    os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")   # unset -> the compiler targets trn3
    os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "1")
    os.environ.setdefault("NKI_LNC1_SHARED_HBM", "0")                  # silences a FutureWarning at LNC=1
    try:
        import_module('nki')
        execute = import_module('nki._standalone.execute')
        driver = import_module('nki.compiler.driver')
        ncc_driver = import_module('nki.compiler.ncc_driver')
        framework = import_module('nki.framework.compiled')
        found = {
            '_resolve_framework_and_get_kernel_frontend': execute._resolve_framework_and_get_kernel_frontend,
            '_build_nki_return_value': driver._build_nki_return_value,
            '_compile_bir_to_neff': driver._compile_bir_to_neff,
            '_tensor_inputs': driver._tensor_inputs,
            'copy_to_outputs': ncc_driver.copy_to_outputs,
            'compile_kernel_to_nir': framework.compile_kernel_to_nir,
        }
    except ModuleNotFoundError as error:
        if error.name in ('nki', 'neuronxcc'):
            raise ToolchainMissing(f'compiling a kernel for trn2 needs nki and neuronx-cc; {error.name} is missing',
                                   name=error.name) from error
        raise RuntimeError(f'{_PIN}; the installed toolchain does not provide them: {error}') from error
    except (ImportError, AttributeError) as error:
        raise RuntimeError(f'{_PIN}; the installed toolchain does not provide them: {error}') from error
    for name, value in found.items():
        scope.setdefault(name, value)


def __getattr__(name):
    if name in _TOOLCHAIN_NAMES:
        _load_toolchain()
        return globals()[name]
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')


def compile_trn2(kernel, *args, artifacts_dir=None, simulate_compiled=False, **kwargs):
    """Compile `kernel` for the given example inputs. Returns (neff_path, outputs_or_None).

    Raises if the kernel does not compile for trn2. `artifacts_dir` must be a new empty folder;
    after the call it holds sg00/instruction_stats.txt (instruction counts per opcode),
    sg00/dma_stats.txt, mempressure.txt and log-neuron-cc.txt.
    """
    _load_toolchain()
    art = artifacts_dir or tempfile.mkdtemp(prefix="neuron_sim_compiled_")
    k, frontend = _resolve_framework_and_get_kernel_frontend(kernel, sys._getframe(1), *args, **kwargs)
    inputs = k._bind_args(args, kwargs)
    opts = replace(k._compile_opts(), artifacts_dir=art, output_path=os.path.join(art, "kernel.neff"),
                   enable_simulation=simulate_compiled)
    nir = compile_kernel_to_nir(k, inputs=inputs, compile_opts=opts, frontend=frontend, enable_cache=False)
    compiled = _compile_bir_to_neff(nir, opts, _tensor_inputs(inputs))
    outs = None
    if simulate_compiled:
        arrays = compiled.prepare_outputs()
        copy_to_outputs(compiled.birsim_outputs, compiled.output_specs, arrays)
        outs = _build_nki_return_value(compiled, arrays)
    neff = None
    for root, _, files in os.walk(art):
        for f in files:
            if f.endswith(".neff"):
                neff = os.path.join(root, f)
    return neff, outs


def instruction_counts(artifacts_dir):
    """{opcode: count} parsed from sg00/instruction_stats.txt of a finished compile."""
    out = {}
    path = os.path.join(artifacts_dir, "sg00", "instruction_stats.txt")
    for line in open(path, encoding="utf-8"):
        cells = [c.strip() for c in line.split("│")]
        if len(cells) >= 3 and cells[2].isdigit():
            out[cells[1]] = int(cells[2])
    return out


def fresh():
    """Return a private copy of this module with the toolchain names bound now.

    The copy has its own globals: replacing its ``_compile_bir_to_neff`` changes what its ``compile_trn2`` calls
    and nothing else. The names are read from the toolchain when the copy is made, so a replacement that is
    installed on ``nki.compiler.driver`` at that moment is the one the copy keeps.
    """
    spec = spec_from_file_location(__name__, __file__)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    module._load_toolchain()
    return module


def namespace():
    """Return the globals of a ``fresh()`` copy as a dictionary (a copy, as ``runpy.run_path`` returns one).

    The functions in it keep the copy's own globals: ``namespace()['compile_trn2'].__globals__`` is where its
    ``_compile_bir_to_neff`` is looked up.
    """
    return dict(vars(fresh()))


def compile_program(kernel, args, tmp_path):
    """Compile ``kernel.function`` into ``tmp_path`` and run the compiled program in the compiler's simulation.

    Returns (outputs, seconds, instruction counts). Uses a ``fresh()`` copy, so the compile step is the one
    ``nki.compiler.driver`` holds when this function is called.
    """
    compiler = fresh()
    start = perf_counter()
    neff, actual = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
    seconds = perf_counter() - start
    assert Path(neff).stat().st_size > 0
    return actual, seconds, compiler.instruction_counts(tmp_path)


ENGINES = {'DVE': 'Vector', 'PE': 'Tensor', 'Activation': 'Scalar', 'Pool': 'GpSimd', 'DMA': 'DMA'}


def resources(folder):
    """Instruction counts per engine, state-buffer bytes per partition and program size of one compiled kernel.

    Reads the compiler's allocation report in ``folder``, which exists only when the kernel was compiled with
    the flag ``--internal-print-after=coloring_allocator_sb``.
    """
    path, = (folder / 'sg00').glob('bir_debug.*after-coloring_allocator_sb*.json')
    function, = json.loads(path.read_text())['functions']
    counts = Counter(ins['engine'] for block in function['blocks'] for ins in block['instructions'])
    assert not counts.keys() - ENGINES.keys(), counts
    intervals = []
    for allocation in function['allocations']:
        for location in allocation['memorylocations']:
            if location['type'] == 'SB' and not location.get('runtime_reserved'):
                assert location['allocated'] and location['dims'][0] == 128
                start = location['addr']
                intervals.append((start, start + location['dims'][1]))
    used = end = 0
    for start, stop in sorted(intervals):
        used += max(0, stop - max(start, end))
        end = max(end, stop)
    return dict(instructions={name: counts[key] for key, name in ENGINES.items()},
                sbuf_bytes_per_partition=used, neff_bytes=(folder / 'kernel.neff').stat().st_size)


def compiled_launch(leaf, args, folder, record_property):
    """Replay the scheduled program with fresh ports on repeat launches.

    The first call for a folder creates it, compiles the leaf and records its resources with ``record_property``;
    later calls write the inputs as ``arg<n>.npy`` and run the lowered program again with the compiler's tables.
    """
    if not folder.exists():
        from nki import _config
        folder.mkdir()
        with _config.neuron_cc_flags('--internal-print-after=hbm_usage'):
            values, _, counts = compile_program(leaf, args, folder)
        record_property(leaf.segment, str((leaf.sbuf_peak, leaf.instructions, counts)))
        return values
    work = folder / 'sg00'
    program, = work.glob('bir_debug.*after-hbm_usage*.json')
    for index, value in enumerate(args):
        np.save(work / f'arg{index}.npy', value)
    outputs = [work / f'value_output_{index}-birsim.npy' for index in range(len(leaf.output_names))]
    for output in outputs:
        output.unlink()
    compiler = Path(find_spec('neuronxcc').origin).parent
    subprocess.run([compiler / 'starfish/bin/walrus_driver', '-i', program, '--pass=bir_sim',
                    '--enable-birsim=true', '--mem-mode=physical', '--enable-check-outputs=false',
                    f'--program-dir={folder}', f'--act-root-json={compiler}/pwp/pwp_bin_trainium/act_info.json',
                    f'--dve-root-json={compiler}/dve/dve_bin_gen3/dve_info.json'], cwd=work, check=True)
    return tuple(np.load(output) for output in outputs)


def _compiled_launch(leaf, args, folder):
    """Compile once per leaf; run its lowered program anew on every subsequent batch."""
    work = folder / 'sg00'
    if not folder.exists():
        from nki import _config
        with _config.neuron_cc_flags('--internal-print-after=hbm_usage'):
            outputs, _, _ = compile_program(leaf, args, folder)
        return outputs

    params = tuple(signature(leaf.function).parameters)[:len(args)]
    for name, array in zip(params, args, strict=True):
        np.save(work / f'{name}.npy', array)
    result_files = [work / f'value_output_{index}-birsim.npy'
                    for index in range(len(leaf.output_names or leaf.writes))]
    for path in result_files:
        path.unlink()
    program, = work.glob('bir_debug.*after-hbm_usage*.json')
    driver = Path(find_spec('neuronxcc').origin).parent / 'starfish/bin/walrus_driver'
    subprocess.run([driver, '-i', program, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                    '--enable-check-outputs=false', f'--program-dir={folder}',
                    f'--act-root-json={(work / "act_info.json").resolve()}'], cwd=work, check=True)
    return tuple(np.load(path) for path in result_files)
