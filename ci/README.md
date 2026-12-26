# Continuous integration

The CI configuration of neuron_sim, written as GitHub Actions workflows.

**These files are not active.** GitHub runs workflows only from `.github/workflows/`. Nothing in this folder
triggers anything.

## Contents

| File | What it is |
|---|---|
| `workflows/reference.yml` | Reference tier: static checks, the reference test suite on a Python and OS matrix, and a wheel install without the toolchain |
| `workflows/simulator.yml` | Simulator tier: the `required` subset on every pull request; every `simulator` and `compiled` test nightly |
| `workflows/publish.yml` | Publishing: on a `vX.Y.Z` tag, check the tag against the version, run the release check, build, and upload with trusted publishing after a reviewer approves |
| `chip.md` | Chip tier: how the Trainium tests run. A description only, with no workflow file |

## The tiers

The tiers follow the three devices. Each one runs where its device can run, as often as its cost allows.

| Tier | Trigger | Runner | What runs | What it shows |
|---|---|---|---|---|
| Static checks (`lint`) | every pull request and push to main | hosted Linux | `ruff check .` (ruff 0.17.7), `tools/check_imports_static.py`, `tools/check_package.py --strict`, `tools/build_manifest.py --check`, `tools/build_docs_catalogue.py --check`, `tools/check_release.py` | the code passes the lint rules that are enforced (see below), every import resolves and every test file collects, the package layout holds, the operator manifest is current, the generated documentation pages and counts match the manifest, the release rules hold |
| Reference (`reference`) | every pull request and push to main | hosted Linux, Python 3.12, 3.13, 3.14; Linux arm, macOS and Windows on Python 3.12 once the repository is public | `pytest -m "not simulator and not compiled and not chip"` | the `reference` device and all host code work on every supported Python |
| Wheel (`wheel`) | every pull request and push to main | hosted Linux | build the wheel, install it in a fresh environment, `python -m neuron_sim.ops.toolchain --require reference`, one `Sim` step, check that `nki` is not installed | the published package installs and runs without the toolchain |
| Simulator, required (`required`) | every pull request | hosted Linux | `python -m neuron_sim.ops.toolchain --require simulator`, then `pytest -m "simulator and required"` | the main kernels still match the reference in the NKI simulator |
| Simulator, full (`full`) | nightly at 02:00 UTC and on manual dispatch | hosted Linux, four parallel jobs by test folder | every `simulator` and `compiled` test; JUnit XML uploaded | every kernel matches the reference in the NKI simulator, and every compiled test passes |
| Chip | nightly when main has changed, on manual dispatch, and for every release tag; never on pull requests | a self-hosted Trainium runner | `tools/run_chip_suite.py` (see `chip.md`) | the kernels and the fused step are correct on Trainium |

Notes:

- `ruff check .` enforces the rules selected in `pyproject.toml` (`[tool.ruff.lint]`) except the ones in its
  `ignore` list. The tree still has findings for those, so they are not enforced yet. Remove a rule from the list
  in the same change that clears its last finding. Ruff is pinned, because a new release can add rules under the
  selected prefixes and turn the job red without a code change.
- `tools/check_imports_static.py` reads every file with `ast` and imports nothing, so it needs only the standard
  library. It is the same check as `tests/tools/test_check_imports_static.py::test_repository_has_no_findings`,
  which is skipped unless `NEURON_SIM_CHECK_IMPORTS=1` is set.
- `--require simulator` runs before the simulator tests. A missing toolchain, or the placeholder packages from
  PyPI, then fails the job with the reason, instead of skipping every simulator test.
- The full simulator job installs `neuronx-cc` as well, so the `compiled` tests run there too.
- The four folder groups of the full job together cover every folder under `tests/` except `tests/chip`,
  `tests/support` and `tests/assets`. A new test folder must be added to one group.
- The Neuron package index is given with `--extra-index-url https://pip.repos.neuron.amazonaws.com`.
  `docs/install.md` explains why.

## Running a tier by hand

The commands of each tier run the same on a developer machine, from the root of a checkout:

```bash
# Static checks
pip install "ruff==0.17.7"
ruff check .
python -B tools/check_imports_static.py
python -B tools/check_package.py --strict
python -B tools/build_manifest.py --check
python -B tools/build_docs_catalogue.py --check
python -B tools/check_release.py

# Reference
pip install ".[test,mesh]" pytest-xdist
pytest -m "not simulator and not compiled and not chip" -n auto -ra

# Simulator (Linux)
pip install ".[test,simulator]" "neuronx-cc>=2.29" pytest-xdist --extra-index-url https://pip.repos.neuron.amazonaws.com
python -m neuron_sim.ops.toolchain --require simulator
pytest -m "simulator or compiled" -n auto -ra
```

## Enabling CI

Do these steps only when the maintainers enable CI:

1. Mark the `required` subset: add `@pytest.mark.required` to the simulator tests that the pull request job
   should run. Keep the subset under about 30 minutes on a 4-core runner. Until tests carry the marker, the
   `required` job collects no tests and fails.
2. Pin every action to a full commit SHA. Each `uses:` line carries the comment
   `# pin to a commit SHA before enabling`. Keep the tag in a trailing comment, for example
   `actions/checkout@<sha>  # v4`.
3. Copy `ci/workflows/reference.yml` and `ci/workflows/simulator.yml` to `.github/workflows/`.
4. Once the repository is public, enable the Linux arm, macOS and Windows entries of the reference matrix
   (the commented `include:` block in `reference.yml`).
5. Protect the main branch: require the `Static checks`, `Reference tests`, `Wheel without the toolchain` and
   `Simulator tests, required subset` checks before a merge.
6. Set up the chip tier as `chip.md` describes. It needs its own approval, because it starts a Trainium
   instance.
7. Copy `ci/workflows/publish.yml` only when the first release is approved. Before that, create the
   environment `pypi` in the repository settings with a required reviewer, and register the repository,
   `publish.yml` and that environment as a trusted publisher on the package index
   (`docs/release-process.md`, Publishing).

## Time and cost

- Hosted runners are free on a public repository.
- On a private repository, hosted minutes are billed. macOS and Windows minutes cost several times more than
  Linux minutes, so the reference matrix runs on Linux only while the repository is private.
- The `required` job is sized to finish within its 60-minute limit. The full simulator tier is the long one;
  each of its four jobs may take up to six hours, the limit of a hosted job. Running it nightly, and skipping a
  night when main has not changed, keeps the cost down.
- The chip tier uses a paid Trainium instance for each run. `chip.md` describes how its cost is kept down.
