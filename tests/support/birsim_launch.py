"""Compile an NKI kernel for trn2 once, then rerun the compiled program in the instruction simulator."""

import subprocess
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from tests.support import compiled
from tests.support.chip_probe import resources


def birsim_launch(kernel, folder):
    from nki import _config

    from neuron_sim.runtime import conv as _conv

    compiler = compiled.namespace()
    package = Path(find_spec('neuronxcc').origin).parent
    work = folder / 'sg00'
    program = None

    def launch(*inputs):
        nonlocal program
        if program is None:
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
                neff, outputs = compiler['compile_trn2'](kernel.function, *inputs, artifacts_dir=str(folder),
                                                         simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            log = (folder / 'log-neuron-cc.txt').read_text()
            assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
            report = resources(folder)
            assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
            program, = work.glob('bir_debug.*after-hbm_usage*.json')
            return outputs
        for name, array in zip(kernel.reads, inputs, strict=True):
            np.save(work / f'{name}.npy', array)
        files = [work / f'value_output_{index}-birsim.npy' for index in range(len(kernel.writes))]
        for path in files:
            path.unlink()
        subprocess.run([package / 'starfish/bin/walrus_driver', '-i', program, '--pass=bir_sim',
                        '--enable-birsim=true', '--mem-mode=physical', '--enable-check-outputs=false',
                        f'--program-dir={folder}', f'--act-root-json={package}/pwp/pwp_bin_trainium/act_info.json'],
                       cwd=work, check=True)
        return tuple(np.load(path) for path in files)

    return launch
