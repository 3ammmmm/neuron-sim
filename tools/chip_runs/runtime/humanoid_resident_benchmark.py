"""Benchmark: the two resident humanoid paths on one Trainium chip.

Built on internal APIs and ``tests/support``. Run it from the repository root:
``python -m tools.chip_runs.runtime.humanoid_resident_benchmark``.
"""

import argparse
import json
import os
import socket
import time
from collections import Counter
from contextlib import nullcontext
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

import numpy as np

from neuron_sim.runtime import launcher, loader, plan
from neuron_sim.runtime import device as _device
from tests.support import kernel_contract_checks as _testing
from tests.support.segment_chip_measure import harness_path

with harness_path():
    from tests.support.mujoco_reference.mjref import mj
    from tests.support.mujoco_reference import mjref
    from tests.support.mujoco_reference import runner
    from tests.support.mujoco_reference import segments

SIZES = (128, 1024, 4096, 8192)
STEPS = 100
PATHS = ('fused', 'default')


def stamp():
    return datetime.now(UTC).isoformat()


def off_chip(account):
    return {name: f'{device}: {item["calls"]} calls, not recorded as chip launches'
            for name, segment in account['segments'].items()
            for device, item in segment['devices'].items() if device != 'trn'}


def summarize(sim, path, size, seconds):
    account = sim.accounting()
    route = launcher.last_run()
    actual = route.get('path', 'segments')
    reasons = {}
    if actual != 'step':
        reasons['fused_step'] = route.get('fallback_reason') or (
            'whole-step fusion is off by default' if path == 'default' else 'plan not selected for whole-step fusion')
    launches = account['launches']
    kernels = Counter((item['segment'], item['kernel']) for item in launches)
    cores = len(account.get('cores', {0: 0}))
    rows, extra = divmod(size, cores)
    tiles = sum((rows + (index < extra) + 127) // 128 for index in range(cores))
    for (name, kernel), calls in kernels.items():
        if kernel and kernel.startswith(('narrowphase_', 'constraint_')) and kernel != 'constraint_assemble':
            reasons[kernel] = f'{name} launched separately per family'
        if name.startswith('solve_') and (calls > tiles * STEPS or sum(key[0] == name for key in kernels) > 1):
            reasons[name] = 'solver launched as several leaf kernels or rounds; see the launch details'
    return dict(path=path, actual=actual, seconds=seconds, env_steps_s=size * STEPS / seconds,
                cores=cores, tiles=tiles, launches_per_step=len(launches) / STEPS,
                sbuf_bytes_per_env=account['totals']['sbuf_peak'], off_chip=off_chip(account), reasons=reasons,
                kernels=[dict(segment=name, kernel=kernel, calls=calls) for (name, kernel), calls in kernels.items()],
                accounting={key: account[key] for key in ('chip_fraction', 'device_segments', 'total_segments',
                                                         'devices', 'totals', 'segments', 'host_copies')})


def check_state(sim, size):
    checked = []
    for name in sorted(sim._fields):
        value = sim.read(name)[name]
        if value.shape[0] != size or not np.isfinite(value).all():
            raise ValueError(f'invalid state: {name}')
        checked.append(name)
    flags = sim.flags()['flags']
    return dict(fields=checked, rows=len(flags), nonzero_flags=int(np.count_nonzero(flags)))


def resident_physics(model, data):
    state = _device.upload(model, data)
    for _, shard in state.shards or ((0, state),):
        for name in shard.initial:
            if not name.startswith(('raster_', 'ray_')):
                for index in range(len(shard.tensors[name])):
                    _device._input(shard, name, index, state.recorder)
    return _testing.resident_view(model, state)


def measure(point, size, cores):
    xml = mjref.model_files('humanoid')[0]
    source = mjref.with_options(mjref.load_model(xml), segments.SOLVER_POINTS[point])
    states = [runner.state_only(source, runner.base_state(xml, source, 0, 7000 + index))
              for index in range(DISTINCT)]
    model = loader.put_model(source).cast(np.float32)
    data = loader.put_data(source, [states[index % len(states)] for index in range(size)], model, np.float32)
    row = dict(point=point, nenv=size, host=socket.gethostname(), utc=stamp(), steps=STEPS,
               mujoco_env_steps_s=mujoco_rate(source, states, size, STEPS, os.cpu_count() or 1))
    for path in PATHS:
        print(point, size, path, stamp(), flush=True)
        with launcher.shards(cores), plan.fused() if path == 'fused' else nullcontext():
            sim = resident_physics(model, data)
            sim.step()
            sim = resident_physics(model, data)
            start = perf_counter()
            sim.step(STEPS)
            elapsed = perf_counter() - start
            row[path] = summarize(sim, path, size, elapsed)
            if size == max(SIZES):
                row[path]['state'] = check_state(sim, size)
            del sim
    return row


def render(side, cores):
    source = mjref.with_options(mjref.load_model(mjref.model_files('humanoid')[0]), segments.SOLVER_POINTS['training'])
    source.cam_resolution[:] = side
    model = loader.put_model(source).cast(np.float32)
    size = 1024
    data = loader.make_data(model, size, np.float32)
    data.qpos[:] = model.qpos0
    data.qvel[:, 0] = np.arange(size) / 16384
    result = dict(side=side, nenv=size, cameras=model.ncam)
    for path in PATHS:
        print('render', side, path, stamp(), flush=True)
        with launcher.shards(cores), plan.fused() if path == 'fused' else nullcontext():
            sim = _testing.resident_view(model, data)
            for _ in range(2):
                start = perf_counter()
                sim.step()
                launcher.run_segment(model, sim._data, 'raster', device='trn')
                elapsed = perf_counter() - start
            result[path] = dict(seconds=elapsed, fps=size * model.ncam / elapsed)
            del sim
    return result


def markdown(report):
    main = next(row for row in report['runs'] if row['point'] == 'training' and row['nenv'] == 8192)
    fused, default = (main[path] for path in PATHS)
    small, large = report['render']

    def fraction(row):
        part = row['accounting']['chip_fraction']
        return f"{part['segments']:.2%} / {part['seconds']:.2%}"

    lines = [
        f"Chip share (segments / time) {fraction(fused)} (explicitly enabled; default path {fraction(default)})  ",
        f"Environment steps/s {fused['env_steps_s']:.2f}, MuJoCo C {main['mujoco_env_steps_s']:.2f}"
        f" (explicitly enabled; default path {default['env_steps_s']:.2f})  ",
        f"One step plus three-camera render, frames/s (64² / 256²) {small['fused']['fps']:.2f} / {large['fused']['fps']:.2f}"
        f" (explicitly enabled; default path {small['default']['fps']:.2f} / {large['default']['fps']:.2f})",
        '', '# humanoid whole-step measurement', '',
        f"{report['host']}, {report['machine']}, {report['utc']}, LNC={report['lnc']}, "
        f"{report['cores']} logical cores. The first two lines use training with 8192 environments; "
        'rendering uses 1024 environments.',
        '', 'fused uses `plan.fused()`; default does not enable fusion; both use K=1 (the default) and float32. '
        'Both operating points disable islands: training 8 iterations, tolerance 0; validation 100 iterations, '
        'tolerance 1e-8. '
        f"Each batch tiles 16 reference initial states cyclically, reloads them after warm-up and times 100 steps "
        f"of wall clock. MuJoCo C uses {report['host_cores']} "
        'threads on the same machine (mujoco_rate in this script).',
        '', 'Segments count accounted calls; time is the sum of blocking execution times, not wall-clock '
        'utilisation. G=1, 128 rows per tile, '
        'each core padded independently; SBUF is the logical peak per partition, not the compiler allocation.', '',
        '|operating point|environments|requested→actual|chip segments/total|segments / time|launches/step|'
        'environment steps/s|MuJoCo C|SBUF B/environment|tiles|',
        '|---|---:|---|---:|---|---:|---:|---:|---:|---:|',
    ]
    for row in report['runs']:
        for path in PATHS:
            run = row[path]
            account = run['accounting']
            lines.append(f"|{row['point']}|{row['nenv']}|{path}→{run['actual']}|"
                         f"{account['device_segments']}/{account['total_segments']}|{fraction(run)}|"
                         f"{run['launches_per_step']:g}|{run['env_steps_s']:.2f}|{row['mujoco_env_steps_s']:.2f}|"
                         f"{run['sbuf_bytes_per_env']}|{run['tiles']}|")
    lines += ['', '## 8192-environment readback', '']
    for row in report['runs']:
        if row['nenv'] == 8192:
            for path in PATHS:
                state = row[path]['state']
                lines.append(f"- {row['point']} / {path}: after 100 steps all {len(state['fields'])} fields are "
                             f"finite; {state['rows']} rows, {state['nonzero_flags']} with nonzero flags.")
    lines += ['', '## Off the chip, and fallbacks', '']
    for path in PATHS:
        for label, key in [('off the chip', 'off_chip'), ('routing and splits', 'reasons')]:
            details = sorted({f'{name}: {reason}' for row in report['runs'] for name, reason in row[path][key].items()})
            lines.append(f"- {path} {label}: {'; '.join(details) or 'none'}.")
    lines += ['', '## Three-camera rendering', '', 'One frame per environment and camera. The combined run is '
              'training, 1024 environments, step + raster measured after one warm-up, readback excluded.', '']
    for item in report['render']:
        lines.append(f"- {item['side']}²: combined run fused / default "
                     f"{item['fused']['fps']:.2f} / {item['default']['fps']:.2f} frames/s.")
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    os.environ.setdefault('NEURON_RT_EXEC_TIMEOUT', '600')
    topology = _device.topology()
    cores = min(topology['cores_per_chip'], topology['visible'])
    machine = Path('/sys/devices/virtual/dmi/id/product_name').read_text().strip()
    report = dict(host=socket.gethostname(), machine=machine,
                  utc=stamp(), host_cores=os.cpu_count() or 1, cores=cores, lnc=topology['lnc'], model='humanoid',
                  K=1, fused='plan.fused()', default='segments', points=segments.SOLVER_POINTS)
    report['runs'] = [measure(point, size, cores) for point in ('training', 'validation') for size in SIZES]
    report['render'] = [render(side, cores) for side in (64, 256)]
    report['finished'] = stamp()
    text = markdown(report)
    args.output.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
    (args.output / 'humanoid-resident.json').write_text(payload + '\n')
    (args.output / 'humanoid-resident.md').write_text(text)


DISTINCT = 16  # distinct seeded states, tiled up to nenv


def mujoco_rate(mjm, states, nenv, steps, threads):
    import mujoco

    sig = int(mujoco.mjtState.mjSTATE_FULLPHYSICS)
    n = mj.mj_stateSize(mjm, sig)
    init = np.zeros((nenv, n))
    for i in range(nenv):
        mj.mj_getState(mjm, states[i % len(states)], init[i], sig)
    datas = [mujoco.MjData(mjm) for _ in range(threads)]
    mj.rollout(mjm, datas, init[: min(nenv, threads)], nstep=1)  # warm-up
    t0 = time.perf_counter()
    mj.rollout(mjm, datas, init, nstep=steps)
    dt = time.perf_counter() - t0
    return nenv * steps / dt


if __name__ == '__main__':
    main()
