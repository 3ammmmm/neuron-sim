# Chip tier

The chip tier runs every test marked `chip`, anywhere under `tests/`, on a NeuronCore of a Trainium instance.
This file describes it.
There is no workflow file for it yet: launching a Trainium instance costs money, and every launch is a
maintainer's approved action.

## When it runs

- Nightly, only when main has changed since the last green chip run.
- On manual dispatch by a maintainer.
- For every release tag (`v*`), before the release is published.
- Never on pull requests. A pull request can come from a fork, and fork code must never reach the runner.

## Where it runs

- On an ephemeral self-hosted runner on a Trainium instance:
  - the instance is started for one job and stopped right after it;
  - the runner registers with a one-time (just-in-time) configuration and takes exactly one job;
  - the instance has no instance role and no stored credentials.
- The instance starts from the AWS Neuron Deep Learning AMI, so the Neuron driver and runtime are present.
- Starting the instance is a maintainer's approved action. Nothing starts one automatically.

## What it runs

```bash
set -euo pipefail   # the suite's exit status survives the pipe into tee
python3.12 -m venv .venv && . .venv/bin/activate
pip install ".[test,trn]" --extra-index-url https://pip.repos.neuron.amazonaws.com
python -m neuron_sim.ops.toolchain --require trainium
python -m neuron_sim.ops.toolchain --json > toolchain.json
python tools/run_chip_suite.py 2>&1 | tee chip.log
```

- `--require trainium` stops the job, with the reason, when the toolchain or the device is not ready.
- `tools/run_chip_suite.py` collects the whole `tests/` tree and keeps the tests marked `chip`: everything
  under `tests/chip`, which `tests/conftest.py` marks, and the `chip` parameters of tests in other folders,
  such as the trainium run of every example in `tests/examples`. It then runs them with `--chip`, shard by
  shard, each shard in its own process and in series (never with pytest-xdist). A test counts only when its
  setup, call and teardown all passed. The script exits non-zero when any collected test was not verified.
- Its first line names the folder of logs and node journals: one `.log`, `.jsonl` and `.exit` file per shard.
  The job copies that folder into `chip-journals/`.
- The benchmark runs after the suite with `tools/bench` (the `bench-*` steps of `tools/release_run/chip_day.sh`).
  It writes one JSON file per configuration under `bench/`, then the summary table as `bench/table.md` and
  `bench/table.json`.
- Chip tests that need `NEURON_RT_VISIBLE_CORES` read it from the environment; the job sets it to the cores of
  the instance.

## Artifacts

Every run keeps:

| File | Contents |
|---|---|
| `toolchain.json` | the versions of Python, NumPy, MuJoCo and the toolchain, and which devices were ready |
| `chip.log` | the console output of `tools/run_chip_suite.py`, with the final count of verified tests |
| `chip-journals/` | per shard: the pytest log, the JSON event journal (collected, started, each phase, reported) and the exit code |
| `bench/` | the benchmark results: one JSON file per configuration, `table.md` and `table.json` |

For a release, these files go with the release notes (see `docs/release-process.md`).

## How results feed operator status

- `op.status` of an operator is `"chip"` only when a chip test of that operator passed on Trainium.
- A green chip run is the evidence for that status. A maintainer updates the status in the operator's
  declaration in a normal change, citing the run.
- A failing chip test is fixed, or the operator's status goes back to the strongest check it still passes.
  Running an operator never changes its status by itself.

## Security rules

- The job triggers only on `workflow_dispatch`, `schedule` and release tags.
- The runner is ephemeral: one job, then the instance stops. Nothing from one job survives to the next.
- The instance has no instance role, so the job cannot reach other cloud resources.
- The job's token has `contents: read` only.
- Every action is pinned to a commit SHA.

## Cost

- One run takes a Trainium instance for the length of the suite, typically one to two hours.
- Run it nightly only when main has changed, and for releases. Per-change runs are not worth their cost: the
  first compile of each model takes about a minute and the device is shared by the whole suite.
- Stop the instance as soon as the job ends.
