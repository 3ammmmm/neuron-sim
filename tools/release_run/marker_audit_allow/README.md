# Marker audit allow lists

`tools/release_run/marker_audit.py` reads every `*.txt` file in this folder. Each line allows one reviewed
finding of the audit, so that `marker_audit.py --strict` stays green without changing a correct test.

Line format:

```
<kind> <nodeid>  # <reason>
```

- `kind` is a finding kind printed by the audit (for example `body-import` or `device-literal`).
- `nodeid` is the node id the audit printed: `tests/x/test_y.py::test_z`, `tests/x/test_y.py::TestK::test_z`,
  or the file path for `collection-import`.
- The reason after `#` is required. Say why the test is right as it is, for example
  `# checks that device='sim' is refused; needs no toolchain`.
- Blank lines and lines starting with `#` are ignored.

Rules the audit enforces:

- A line without a reason allows nothing and is reported as `allow-line`.
- A line that matches no finding is reported as `stale-allow`. Remove it when the test changes or goes away.
- Both count as certain findings, so `--strict` fails on them.

Never change a test only to silence the audit: either add the marker the audit asks for, or add a line here
with the reason. `--show-allowed` prints the allowed findings with their reasons.
