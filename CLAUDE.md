# NMRawr

NMR peak-list comparison (assigned CSP, assignment-free CSD) and, in later phases, peak
tracking through titration and temperature series with a GUI. Early development: phase 0 (the
analysis library ported from the CSD notebooks) is done, phase 1 (spectra and peak picking) is in
progress.

The plan, decisions, phases, status and the deliberate differences from the notebook code are in
`docs/PLAN.md`. Read it before designing anything, and do not copy it here.

## Setup and commands

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/pytest            # tests
.venv/bin/ruff check .      # lint; must pass
```

Regression tests read research data from `$NMRAWR_TESTDATA` (default `/data/tuttle/nmrdata`)
and skip when it is absent. Never copy that data into the repository; it is public.

`tests/test_star.py` has one test that fetches a BMRB entry; it runs only with
`NMRAWR_ONLINE=1`.

PyMOL: use PyMOL 3 (`/usr/software/pymol/bin/pymol`, licensed, works from the command line and
as a library in its own Python 3.10). The `pymol` first on the PATH is an old 2.5.4 in the base
conda environment that cannot read the PyMOL 3 licence. `tests/test_pymol_run.py` runs generated
scripts in PyMOL 3 (`$NMRAWR_PYMOL`) and skips when it is absent.

## Conventions

- Every `.py` file starts with `# SPDX-License-Identifier: GPL-3.0-or-later`.
- Peak tables follow the columns in `src/nmrawr/peaks.py`; match peaks between lists by the
  normalised `label`, and refer to peaks by peak list and peak number, never by row position.
- No global state; behaviour is set by explicit parameters.
- Use `logging`, never `print`. Plot functions return figures and never call `show()`.
- The analysis library has no GUI imports.
- The notebook code (`tests/reference/csd_analysis_ref.py`, do not edit it) is a reference to
  check against, not ground truth: the owner's scripts are not infallible. Where they are wrong
  or fragile, do better, and record each difference in `docs/PLAN.md` ("Deliberate
  differences") with a test; otherwise match them.
- `old_scripts/` is kept as it was; do not edit it.

## Working rules

- Before saying work is done, run `ruff check .`, and `pytest` when code, tests or
  pyproject.toml changed (not for documentation alone); report failures with output.
- After packaging changes (pyproject.toml build or metadata sections): `uv build` and
  `uvx 'twine>=7' check --strict dist/*` (older twine rejects metadata 2.5).
- Do not add a dependency without discussing it; its license must be compatible with GPL v3.
- Commit only when asked, with the GitHub no-reply address. Do not push; the owner pushes.
